NVCC = nvcc
NVCCFLAGS = -O3 -std=c++11

SRC_DIR = src
INCLUDE_DIR = include
BUILD_DIR = build

TARGET = program

CPP_SOURCES = main.cpp
CU_SOURCES = $(SRC_DIR)/matrix.cu $(SRC_DIR)/nn.cu

CPP_OBJECTS = $(BUILD_DIR)/main.o
CU_OBJECTS = $(BUILD_DIR)/matrix.o $(BUILD_DIR)/nn.o

HEADERS = $(INCLUDE_DIR)/matrix.cuh $(INCLUDE_DIR)/nn.cuh

all: $(TARGET)

$(TARGET): $(CPP_OBJECTS) $(CU_OBJECTS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^

$(BUILD_DIR)/%.o: %.cpp $(HEADERS)
	@mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -I$(INCLUDE_DIR) -c $< -o $@

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cu $(HEADERS)
	@mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -I$(INCLUDE_DIR) -c $< -o $@

clean:
	rm -rf $(BUILD_DIR)/*.o $(TARGET)

.PHONY: all clean
