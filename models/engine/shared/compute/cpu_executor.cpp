#include "cpu_executor.h"

#include <omp.h>

void histream::cpu::applyThreadCount(int threads)
{
    omp_set_num_threads(threads);
}
