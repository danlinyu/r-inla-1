#include <assert.h>
#include <math.h>
#include <omp.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

//#define GMRFLib_ATOMIC_LOAD_PTR(target_ptr) __atomic_load_n((target_ptr), __ATOMIC_ACQUIRE)
//#define GMRFLib_ATOMIC_STORE_PTR(target_ptr, val) __atomic_store_n((target_ptr), (val), __ATOMIC_RELEASE)
// #define Calloc(n, type) ((type *) calloc((size_t)(n), sizeof(type)))

/*

  This illustrate how to initialize local static cache
  
  Without this exact pattern, three independent failure modes can silently corrupt memory or leak allocations under multi-threading.

  1. Re-reading Inside critical Prevents Double-Initialization & Leaks
  
  - What happens without it: Two threads check if (!e) simultaneously before initialization finishes. Both see NULL, and both queue
  up at #pragma omp critical. When Thread 1 finishes, Thread 2 enters the critical block and—if it doesn't re-read e—allocates the
  buffer a second time, leaking the first allocation and potentially freeing/overwriting memory Thread 1 is already using.
  
  2. ATOMIC_STORE_PTR(..., RELEASE) Guarantees Data Is Written Before the Pointer Is Published

  - What happens without it: Compilers and CPUs (especially ARM/Apple Silicon, and aggressively optimizing compilers on x86_64) are
  allowed to reorder independent memory writes. Without a release barrier, the write e = ee can become visible in RAM before the
  writes into ee->map[j] = j finish flushing from Thread 1's store buffer.

  - Result: Thread 2 sees e != NULL, skips the critical section, and reads uninitialized zeros or garbage from ee->map.
  
  3. ATOMIC_LOAD_PTR(..., ACQUIRE) Guarantees Fresh Reads & Prevents Compiler Caching

  What happens without it:

  - Compiler optimization: Under C/C++ rules, reading a non-atomic shared variable (e) while another thread writes to it is
  undefined behavior. The compiler is legally allowed to read e once into a register or hoist the check out of a loop.
  
  - CPU cache ordering: Without an acquire barrier paired with the writer's release barrier, Thread 2's CPU core is not forced
  to synchronize its cache lines with Thread 1 before reading cache_ptr->map[tnum].
  
  4. Summary Rule of Thumb
  
  - RELEASE on store = "Finish all array/struct writes first, then publish the pointer."
  
  - ACQUIRE on load = "Read the pointer first, then fetch the fresh array/struct contents."
  
  - Zero runtime cost after init: On x86_64, ACQUIRE loads and RELEASE stores compile to ordinary MOV instructions (zero hardware
  fence overhead)—you only pay for a compiler barrier while making your code 100% immune to data races across both x86_64 and ARM64.
  
*/

void inla_stress_test224(void)
{
	const int MAX_THREADS = 256;
	const int N_TEST = 1000;
	typedef struct {
		int *map;
	} cache_tp;

	printf("Run stress test %1d times with num_threads=%1d MAX_THREADS=%1d\n", N_TEST, omp_get_max_threads(), MAX_THREADS);

	for (int k = 0; k < N_TEST; k++) {
		static cache_tp *e = NULL;

#pragma omp parallel for num_threads(MAX_THREADS)
		for (int i = 0; i < MAX_THREADS; i++) {
			int tnum = omp_get_thread_num();
			cache_tp *cache_ptr = GMRFLib_ATOMIC_LOAD_PTR(&e);
			if (!cache_ptr) {
#pragma omp critical
				{
					cache_ptr = GMRFLib_ATOMIC_LOAD_PTR(&e);
					if (!cache_ptr) {
						cache_tp *etmp = Calloc(1, cache_tp);
						etmp->map = Calloc(MAX_THREADS, int);
						for (int j = 0; j < MAX_THREADS; j++) {
							etmp->map[j] = j;
						}
						GMRFLib_ATOMIC_STORE_PTR(&e, etmp);
						cache_ptr = etmp;
					}
				}
			}
			assert(cache_ptr->map[tnum] == tnum);
		}

		free(e->map);
		free(e);
		e = NULL;
	}

	printf("All %1d stress-test iterations passed!\n", N_TEST);
}
