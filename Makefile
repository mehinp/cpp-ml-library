CXX := /opt/homebrew/bin/g++-15
CXXFLAGS := -std=gnu++20 -O3 -DNDEBUG

SRC := \
    main.cpp \
    load_data.cpp \
    matrix-func/*.cpp \
    gradients/*.cpp \
    neural-net/*.cpp

OUT := ./build/nn_fast.out

all:
	$(CXX) $(CXXFLAGS) $(SRC) -o $(OUT)

clean:
	rm -f $(OUT)
