// Copyright 2026 Pierre Talbot, Frederic Pinel

#include <limits>
#include <random>
#include <iostream>
#include <chrono>
#include <source_location>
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

  CUDA MinimumData(unsigned int vertices, unsigned int edges)
  : edge(edges*2), min_dist(vertices)
  {}
};

void reset_dist(auto& d) {
    // d[0] is the target
    d[0].meet_bot();
    for (size_t i=1; i < d.size(); ++i) {
        d[i].join_top();
    }
}

/* minimum distance for a directed graph */
__global__ void compute_grid_min_d_dir(MinimumData* m_ptr) {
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

static void cpu_bfs(const bt::unique_ptr<MinimumData, bt::managed_allocator>& data, bool show) 
{
    const std::source_location& location = std::source_location::current();
    cout << location.function_name() << endl;

    unsigned int vertices{static_cast<unsigned int>(data->min_dist.size())};
    reset_dist(data->min_dist);
    data->iterations = 0;

    auto cpu_start = steady_clock::now();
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

static void gpu_bfs(const bt::unique_ptr<MinimumData, bt::managed_allocator>& data, int b, bool show) 
{
    const std::source_location& location = std::source_location::current();
    cout << location.function_name() << endl;

    unsigned int vertices{static_cast<unsigned int>(data->min_dist.size())};
    reset_dist(data->min_dist);
    data->iterations = 0;

    // on gpu, using a grid-parallel fixpoint algorithm.
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float elapsed_ms{0};

    int device = 0, maxShmemSz = 0, nProc = 0, maxBlocksPerSM = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&maxShmemSz, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    cudaDeviceGetAttribute(&nProc, cudaDevAttrMultiProcessorCount, device);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxBlocksPerSM, compute_grid_min_d_dir, TPB, 0);
    int blocks = std::min(b, maxBlocksPerSM * nProc);
    cout << "\t" << blocks <<  " blocks (max=" << maxBlocksPerSM  << "*" << nProc << "=" << maxBlocksPerSM * nProc << ")";
    cout << " with cooperative_groups";
    cout << " shared mem max=" << maxShmemSz/1024 << " kib" << endl;

    dim3 dimBlock(TPB, 1, 1);
    dim3 dimGrid(blocks, 1, 1);  
    auto pdata = data.get();
    void *args[] = { &pdata };
    auto gpu_start = steady_clock::now();
    cudaEventRecord(start, 0);
    CUDAEX( cudaLaunchCooperativeKernel(compute_grid_min_d_dir, dimGrid, dimBlock, args) );
    CUDAEX( cudaDeviceSynchronize() );
    cudaEventRecord(stop, 0);

    cudaEventSynchronize(stop);
    auto gpu_stop = steady_clock::now();
    cudaEventElapsedTime(&elapsed_ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    if (show) {
        cout << "\tminimum distances: ";
        for (size_t i = 0; i < vertices; ++i) {
            if (!data->min_dist[i].is_top()) {
                cout << "d[" << i << "]=" << data->min_dist[i] << " ";
            }
        }
        cout << endl;
    }
    cout << "\titerations: " << data->iterations;
    cout << "\telapsed (cuda): " << elapsed_ms << "ms\n";
    cout << "\telapsed (host): " << duration_cast<milliseconds>(gpu_stop - gpu_start).count() << "ms\n";
}

static void ref_bfs(Graph g, solution *psol, bool show) 
{
    const std::source_location& location = std::source_location::current();
    cout << location.function_name() << endl;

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

int main(int argc, char** argv) 
{
    if (argc < 3) {
        cerr << "usage: " << argv[0] << " blocks graph-file [show-graph?]\n";
        return 1;
    }
    unsigned int blocks{static_cast<unsigned int>(std::stoul(argv[1], nullptr, 10))};
    char *graph_file = argv[2];  // provided functions need c types
    bool show = (argc >= 4);  // anything will do

    cout << "loading Stanford " << graph_file << "...\n";
    Graph g = load_graph_binary(graph_file);
    unsigned int vertices, edges;
    vertices = g->num_nodes;
    edges = g->num_edges;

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
    cout << "edges " << edges << ", vertices " << vertices << ", initialized." << endl;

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

    for (unsigned int i = 0; i < vertices; ++i) {
        if (sol.distances[i] != -1 
                && !cpu_data->min_dist[i].is_top()
                && cpu_data->min_dist[i] != sol.distances[i]) {
            cerr << "Ref-CPU distances mismatch!\n";
            break;
        }
    }
    free(sol.distances);

    // Fixpoint GPU
    auto gpu_data = bt::make_unique<MinimumData, bt::managed_allocator>(vertices, edges);
    gpu_data->edge = cpu_data->edge;
    gpu_bfs(gpu_data, blocks, show);

    for (unsigned int i=0; i < vertices; ++i) {
        if (cpu_data->min_dist[i] != gpu_data->min_dist[i]) {
            cerr << "CPU-GPU distances mismatch!\n";
            break;
        }
    }

    return 0;
}

