// CPU 执行器的 OpenMP 入口；线程数的解析和限幅由调用方完成。

#include "cpu_executor.h"

#include <omp.h>

// 设置后续 OpenMP 并行区的线程数，不在此处启动任务。
void histream::cpu::applyThreadCount(int threads)
{
    omp_set_num_threads(threads);
}
