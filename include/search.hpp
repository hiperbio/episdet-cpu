#ifndef SEARCH_H_
#define SEARCH_H_

#include <stdint.h>

void* epistasisDetectionSearch_coordinator(void* arg);

void epistasisDetectionSearch_worker(uint32_t* datasetControls, uint32_t* datasetCases, int numControls, int numCases, int numSnps, int numSamples, const float* lgammaTable, const float* partialScoresTable, int* snp_map, float* bestScore_output, int* bestComb_output);

#endif
