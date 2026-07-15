#include <stdio.h>
#include <stdlib.h>
#include <string>

#include <iostream>
#include <vector>
#include <chrono>

#include "graph.h"

#define USE_BINARY_GRAPH 1

struct solution
{
  int *distances;
};

void reference_bfs_top_down(Graph graph, solution* sol);

int main(int argc, char** argv) {
    using std::cout;
    using std::cerr;
    using std::string;
    using std::endl;
    using namespace std::chrono;

    if (argc < 2) {
        cerr << "Usage: <path/to/graph/file>\n";
        exit(1);
    }
    string graph_filename{argv[1]};
    Graph g;
    cout << "Loading graph...\n";
    if (USE_BINARY_GRAPH) {
      g = load_graph_binary(graph_filename.c_str());
    } else {
        g = load_graph(argv[1]);
        cout << "Storing binary form of graph!\n";
        store_graph_binary(graph_filename.append(".bin").c_str(), g);
        free_graph(g);
        exit(1);
    }
    //print_graph(g);
    cout << "----------------------------------------------------------\n";
    printf("num_nodes=%d\n", g->num_nodes);
    printf("num_edges=%d\n", g->num_edges);

    for (int i=0; i<g->num_nodes; i++) {
        int start_edge = g->outgoing_starts[i];
        int end_edge = (i == g->num_nodes-1) ? g->num_edges : g->outgoing_starts[i+1];
        printf("node %d x%d edges idx=[%d, %d[ : ", i, start_edge - end_edge, start_edge, end_edge);
        for (int j=start_edge; j<end_edge; j++) {
            int target = g->outgoing_edges[j];
            printf("%d ", target);
        }
        printf("\n");
    }

    solution sol;
    sol.distances = (int*)malloc(sizeof(int) * g->num_nodes);
    auto t0 = steady_clock::now();

    reference_bfs_top_down(g, &sol);

    auto t1 = steady_clock::now();
    cout << "----------------------------------------------------------\n";
    for (int j=0; j<g->num_nodes; j++) {
        cout << "Node " << j << " dist=" << sol.distances[j] << endl;
    }
    cout << "----------------------------------------------------------\n";
    cout << "Elapsed: " << duration_cast<milliseconds>(t1-t0).count() << "ms\n";

    free(sol.distances);
    free_graph(g);
    return 0;
}

