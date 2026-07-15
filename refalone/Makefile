all: brefs 
.PHONY: all

brefs: main.cpp 
	g++ -I../ -std=c++11 -fopenmp -O3 -g -o brefs main.cpp graph.cpp ref_bfs.o
	g++ -fsanitize=address -I../ -std=c++11 -fopenmp -Og -g -o brefs.asan main.cpp graph.cpp ref_bfs.o

clean:
	rm -rf brefs brefs.asan *~ *.*~
