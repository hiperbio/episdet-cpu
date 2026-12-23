CC = mpiCC
FLAGS = -I include -Ofast -DB_SIZE=$(bsize) -DMAX_COUNT=$(maxcount)

a64fx: src/episdet-cpu.cpp src/search.cpp src/scoring.cpp src/vector_sve.cpp
	@mkdir -p bin
	$(CC) -o bin/episdet-cpu $^ -march=armv8.2-a+sve -mcpu=a64fx -fopenmp $(FLAGS)

zen2: src/episdet-cpu.cpp src/search.cpp src/scoring.cpp src/vector_avx2.cpp
	@mkdir -p bin
	$(CC) -o bin/episdet-cpu $^ -march=znver2 -fopenmp $(FLAGS)

spr: src/episdet-cpu.cpp src/search.cpp src/scoring.cpp src/vector_avx512.cpp
	@mkdir -p bin
	$(CC) -o bin/episdet-cpu $^ -march=sapphirerapids -fopenmp $(FLAGS)


clean:
	rm bin/episdet-cpu
