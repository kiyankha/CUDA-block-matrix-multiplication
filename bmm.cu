// ONLY MODIFY THIS FILE!
// YOU CAN MODIFY EVERYTHING IN THIS FILE!

#include "bmm.h"

#define tx threadIdx.x
#define ty threadIdx.y
#define tz threadIdx.z

#define bx blockIdx.x
#define by blockIdx.y
#define bz blockIdx.z

// TILEX and TILEY are used to set the number of threads in a CUDA block
#define TILEX 32
#define TILEY 16

// you may define other parameters here!
// you may define other macros here!
// you may define other functions here!

dim3 getDimGrid(const int m, const int n)
{
	dim3 dimGrid(n / TILEX, n / TILEY);
	return dimGrid;
}
dim3 getDimBlock(const int m, const int n)
{
	dim3 dimBlock(TILEX, TILEY);
	return dimBlock;
}
__global__ void kernelFunc(float *ad, float *bd, float *cd, const int m, const int n)
{
	int Row = by * TILEY + ty;
	int Col = bx * TILEX + tx;

	float sum = 0.0f;

	// TILEX > TILEY
#if TILEX >= TILEY
	__shared__ float Ads[TILEY][TILEX];
	__shared__ float Bds[TILEX][TILEX];
	int n_phase = n / TILEX;

	for (int i = 0; i < n_phase; i++)
	{
		Ads[ty][tx] = ad[Row * n + (i * TILEX + tx)];

		for (int j = 0; j < TILEX / TILEY; j++)
		{
			Bds[j * TILEY + ty][tx] = bd[(i * TILEX + j * TILEY + ty) * n + Col];
		}
		__syncthreads();

		for (int k = 0; k < TILEX; k++)
		{
			sum += Ads[ty][k] * Bds[k][tx];
		}
		__syncthreads();
	}
#else
	// TILEX < TILEY
	__shared__ float Ads[TILEY][TILEY];
	__shared__ float Bds[TILEY][TILEX];
	int n_phase = n / TILEY;

	for (int i = 0; i < n_phase; i++)
	{
		for (int j = 0; j < TILEY / TILEX; j++)
		{
			Ads[ty][j * TILEX + tx] = ad[Row * n + (i * TILEY + j * TILEX + tx)];
		}

		Bds[ty][tx] = bd[(i * TILEY + ty) * n + Col];

		__syncthreads();

		for (int k = 0; k < TILEY; k++)
		{
			sum += Ads[ty][k] * Bds[k][tx];
		}
		__syncthreads();
	}
#endif
	cd[Row * n + Col] = sum;
}
