#pragma once

cudaStream_t getCudaStream();

/** True once the stream of mumax+ exists (and so its CUDA context). */
bool cudaStreamCreated();
