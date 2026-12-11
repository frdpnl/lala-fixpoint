// Copyright 2026 Pierre Talbot, Frederic Pinel

#include <limits>
#include <random>
#include <iostream>
#include <chrono>
#include <locale>
#include "battery/vector.hpp"
#include "battery/allocator.hpp"
#include "battery/unique_ptr.hpp"
#include "battery/memory.hpp"
#include "lala/ub.hpp"
#include "lala/fixpoint.hpp"

#include "ref/graph.h"

#define TPB 256

namespace cg = cooperative_groups;
namespace bt = battery;
using namespace lala;

using namespace std::chrono;
using std::cout;
using std::cerr;
using std::string;
using std::endl;

struct solution
{
  int *distances;
};

void reference_bfs_top_down(Graph graph, solution* sol);

struct MinimumData {
  int iterations;
  bt::vector<unsigned int, bt::managed_allocator> edge;  // each edge defined by pair of vertices: V2 V4 ...
  bt::vector<UB<unsigned int>, bt::managed_allocator> min_dist;  // minimum distances from i to sink

  CUDA MinimumData(unsigned int vertices, unsigned int edges) : edge(edges*2), min_dist(vertices) {}
};

void reset_dist(auto& d) {
    // d[0] is the target
    d[0].meet_bot();
    for (size_t i=1; i < d.size(); ++i) {
        d[i].join_top();
    }
}

/* minimum distance for a directed graph */
__global__ void compute_grid_min_d_dag(MinimumData* m_ptr) {
  MinimumData& m = *m_ptr;
  bt::unique_ptr<GridAsynchronousFixpointGPU, bt::global_allocator> fp_engine_ptr;
  auto g = cg::this_grid();
  GridAsynchronousFixpointGPU& fp_engine = bt::make_unique_grid(fp_engine_ptr, g);
  m.iterations = fp_engine.fixpoint(
      m.edge.size()/2,  /* /2: edges are pairs of vertices */
      [&](int i) {  unsigned int left_ver = m.edge[2*i];
                    unsigned int right_ver = m.edge[2*i+1];
                    return (m.min_dist[left_ver].is_top() ? false : m.min_dist[right_ver].meet(1 + m.min_dist[left_ver]));
                 }
  );
  g.sync();
}

static void gpu_bfs(const bt::unique_ptr<MinimumData, bt::managed_allocator>& data, int blocks, bool prefetch, bool show) 
{
    cout << __func__ << endl;

    // on gpu, using a grid-parallel fixpoint algorithm.
    int device = 0, maxShmemSz = 0, maxBlocksPerSM = 0;
    cudaGetDevice(&device);
    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, device);
    cudaDeviceGetAttribute(&maxShmemSz, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxBlocksPerSM, compute_grid_min_d_dag, TPB, 0);
    cout << "\t" << blocks <<  " blocks (max " << maxBlocksPerSM  << " block/SM *" << deviceProp.multiProcessorCount << " SM";
    cout << " is " << maxBlocksPerSM * deviceProp.multiProcessorCount << ")";
    cout << " with cooperative_groups, ";
    cout << "shared mem max " << maxShmemSz/1024 << " kiB, ";
    cout << "concurrent access is " << deviceProp.concurrentManagedAccess << ".\n";

    auto gpu_start = steady_clock::now();

    unsigned int vertices{static_cast<unsigned int>(data->min_dist.size())};
    // TODO move to kernel, but then prefetch before!
    reset_dist(data->min_dist);
    data->iterations = 0;

    if (prefetch) {
        CUDAEX( cudaMemPrefetchAsync(data->edge.data(), data->edge.size()*sizeof(data->edge[0]), device) );
        CUDAEX( cudaMemPrefetchAsync(data->min_dist.data(), data->min_dist.size()*sizeof(data->min_dist[0]), device) );
    }

    auto pdata = data.get();
    void *args[] = { &pdata };
    dim3 dimGrid(blocks, 1, 1); 
    dim3 dimBlock(TPB, 1, 1);

    CUDAEX( cudaLaunchCooperativeKernel(compute_grid_min_d_dag, dimGrid, dimBlock, args) );
    CUDAEX( cudaDeviceSynchronize() );

    auto gpu_stop = steady_clock::now();

    if (show) {
        cout << "\tminimum distances: ";
        for (size_t i = 0; i < vertices; ++i) {
            if (!data->min_dist[i].is_top()) {
                cout << "d[" << i << "]=" << data->min_dist[i] << " ";
            }
        }
        cout << endl;
    }
    cout << "\titerations: " << data->iterations << endl;
    cout << "\telapsed (host): " << duration_cast<milliseconds>(gpu_stop - gpu_start).count() << "ms\n";
}

static void ref_bfs(Graph g, solution *psol, bool show) 
{
    cout << __func__ << endl;

    if (show) {
        cout << "\tgraph format: ";
        for (int i = 0; i < g->num_nodes; i++) {
            cout << i << "->";
            int start_edge = g->outgoing_starts[i];
            int end_edge = (i == g->num_nodes-1) ? g->num_edges : g->outgoing_starts[i+1];
            for (int j = start_edge; j < end_edge; j++) {
                int target = g->outgoing_edges[j];
                cout << target << ",";
            }
            cout << " ";
        }
        cout << endl;
    }

    auto cpu_start = steady_clock::now();
    reference_bfs_top_down(g, psol);
    auto cpu_stop = steady_clock::now();

    if (show) {
        cout << "\tminimum distances: ";
        for (int i = 0; i < g->num_nodes; i++) {
            if (psol->distances[i] != -1) {
                cout << "d[" << i << "]=" << psol->distances[i] << " ";
            }
        }
        cout << endl;
    }
    cout << "\telapsed: " << duration_cast<milliseconds>(cpu_stop - cpu_start).count() << "ms\n";
}

static void cpu_bfs(const bt::unique_ptr<MinimumData, bt::managed_allocator>& data, bool show) 
{
    cout << __func__ << endl;

    auto cpu_start = steady_clock::now();
    
    unsigned int vertices{static_cast<unsigned int>(data->min_dist.size())};
    reset_dist(data->min_dist);
    data->iterations = 0;

    // on cpu, using a sequential fixpoint algorithm.
    GaussSeidelIteration fp_engine;
    data->iterations = fp_engine.fixpoint(
          data->edge.size()/2,  /* /2: edges are pairs of vertices */
          [&](int i) {  unsigned int left_ver = data->edge[2*i];
                        unsigned int right_ver = data->edge[2*i+1];
                        return (data->min_dist[left_ver].is_top() ? false : data->min_dist[right_ver].meet(1 + data->min_dist[left_ver]));
                     }
    );

    auto cpu_stop = steady_clock::now();

    if (show) {
        cout << "\tminimum distances: ";
        for (size_t i = 0; i < vertices; ++i) {
            if (!data->min_dist[i].is_top()) {
                cout << "d[" << i << "]=" << data->min_dist[i] << " ";
            }
        }
        cout << endl;
    }
    cout << "\titerations: " << data->iterations << endl;
    cout << "\telapsed: " << duration_cast<milliseconds>(cpu_stop - cpu_start).count() << "ms\n";
}

int main(int argc, char** argv) 
{
    if (argc < 3) {
        cerr << "usage: " << argv[0] << " blocks graph-file [prefetch?] [show-graph?]\n";
        return 1;
    }
    std::locale cur_loc = cout.imbue(std::locale("en_US"));

    unsigned int blocks{static_cast<unsigned int>(std::stoul(argv[1], nullptr, 10))};
    char *graph_file = argv[2];  // provided functions need c types
    bool prefetch = (argc >= 4);  // anything will do
    bool show = (argc >= 5);  // anything will do

    cout << "loading file " << graph_file << "... ";
    Graph g = load_graph_binary(graph_file);
    unsigned int vertices, edges;
    vertices = g->num_nodes;
    edges = g->num_edges;
    cout << "read " << edges << " edges, "<<  vertices << " vertices.\n";

     // Reference implementation (Stanford)
    solution sol;
    sol.distances = (int*)malloc(sizeof(int) * vertices);

    ref_bfs(g, &sol, show);

    // Fixpoint CPU 
    auto cpu_data = bt::make_unique<MinimumData, bt::managed_allocator>(vertices, edges);
    int e = 0;  // edge vector index, 0 <= e < 2*edges
    for (int i = 0; i < vertices; i++) {
        int start_edge = g->outgoing_starts[i];
        int end_edge = (i == vertices-1) ? edges : g->outgoing_starts[i+1];
        for (int j = start_edge; j < end_edge; j++) {
            int target = g->outgoing_edges[j];
            cpu_data->edge[2*e] = i;
            cpu_data->edge[2*e+1] = target;
            ++e;
        }
    }

    if (show) {
        cout << "\tedges: ";
        // poor man's sort:
        for (unsigned int v = 0; v < vertices; ++v) {
            cout << v << "->";
            for (unsigned int left = 0; left < edges; ++left) {
                if (cpu_data->edge[2*left] == v) {
                    cout << cpu_data->edge[2*left+1];
                    cout << ",";
                }
            }
            cout << " ";
        }
        cout << endl;
    }
    free_graph(g);

    cpu_bfs(cpu_data, show);

    bool correct{true};
    for (unsigned int i = 0; i < vertices; ++i) {
        correct = ((sol.distances[i] == -1 && cpu_data->min_dist[i].is_top())
                || (sol.distances[i] == 0 && cpu_data->min_dist[i].is_bot())
                || cpu_data->min_dist[i] == sol.distances[i]);
        if (!correct) {
            break;
        }
    }
    cout << (correct ? "Ref == CPU" : "error! Ref <> CPU") << " distances\n";
    free(sol.distances);

    // Fixpoint GPU
    auto gpu_data = bt::make_unique<MinimumData, bt::managed_allocator>(vertices, edges);
    gpu_data->edge = cpu_data->edge;
    gpu_bfs(gpu_data, blocks, prefetch, show);

    for (unsigned int i=0; i < vertices; ++i) {
        correct = cpu_data->min_dist[i] == gpu_data->min_dist[i];
        if (!correct) {
            break;
        }
    }
    cout << (correct ? "GPU == CPU" : "error! GPU <> CPU") << " distances\n";

    return 0;
}

