#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <stdio.h>
#include <cuda_device_runtime_api.h>
#include "cuda_img.h"

//-----------------------------------------------------------------------------------
//GRAYSCALE -> NTSC metoda
__global__ void kernel_grayscale(CudaImg t_color_cuda_img, CudaImg t_bw_cuda_img)
{
    //CUDA kontrola validního místa
    int l_y = blockDim.y * blockIdx.y + threadIdx.y;
    int l_x = blockDim.x * blockIdx.x + threadIdx.x;
    //Kdyžtak odchod
    if (l_y >= t_color_cuda_img.m_size.y) return;
    if (l_x >= t_color_cuda_img.m_size.x) return;

	//ziskej pixel z barevneho obrazku
    uchar3 l_bgr = t_color_cuda_img.at3(l_y, l_x);

    //uloz do noveho                             vypocet
    t_bw_cuda_img.at1(l_y, l_x).x = l_bgr.x * 0.11f + l_bgr.y * 0.59f + l_bgr.z * 0.30f;
}

void cu_run_grayscale(CudaImg t_color_cuda_img, CudaImg t_bw_cuda_img)
{
    cudaError_t l_cerr;

    // Grid creation, size of grid must be equal or greater than images
    int l_block_size = 16;
    dim3 l_blocks((t_color_cuda_img.m_size.x + l_block_size - 1) / l_block_size, (t_color_cuda_img.m_size.y + l_block_size - 1) / l_block_size);
    dim3 l_threads(l_block_size, l_block_size);
    kernel_grayscale << < l_blocks, l_threads >> > (t_color_cuda_img, t_bw_cuda_img);

    if ((l_cerr = cudaGetLastError()) != cudaSuccess)
        printf("CUDA Error [%d] - '%s'\n", __LINE__, cudaGetErrorString(l_cerr));

    cudaDeviceSynchronize();
}
//-----------------------------------------------------------------------------------
//FLAGSSSSSSSSSSS

__global__ void kernel_queerscale(CudaImg t_color_cuda_img, CudaImg t_alfa_cuda_img)
{
    //CUDA kontrola validního místa
    int l_y = blockDim.y * blockIdx.y + threadIdx.y;
    int l_x = blockDim.x * blockIdx.x + threadIdx.x;

    //Kdyžtak odchod
    if (l_y >= t_color_cuda_img.m_size.y) return;
    if (l_x >= t_color_cuda_img.m_size.x) return;

    // získej BGR pixel
    uchar3 l_bgr = t_color_cuda_img.at3(l_y, l_x);

    int rozdel_na_sestiny = t_color_cuda_img.m_size.y / 6;
    uchar4 pokus;
	if (l_y < rozdel_na_sestiny)
	{
		pokus.x = 0;
		pokus.y = 0;
		pokus.z = 255;
		pokus.w = 255;
	}
	else if (l_y < rozdel_na_sestiny * 2)
	{
		pokus.x = 0;
		pokus.y = 128;
		pokus.z = 255;
		pokus.w = 255;
	}
	else if (l_y < rozdel_na_sestiny * 3)
	{
		pokus.x = 0;
		pokus.y = 255;
		pokus.z = 255;
		pokus.w = 255;
	}
	else if (l_y < rozdel_na_sestiny * 4)
	{
		pokus.x = 0;
		pokus.y = 255;
		pokus.z = 0;
		pokus.w = 255;
	}
	else if (l_y < rozdel_na_sestiny * 5)
	{
		pokus.x = 255;
		pokus.y = 128;
		pokus.z = 0;
		pokus.w = 255;
	}
    else {
        pokus.x = 255;
        pokus.y = 0;
        pokus.z = 127;
        pokus.w = 255;
    }


    // uložíme nové hodnoty do ALFA obrázku
    t_alfa_cuda_img.at4(l_y, l_x) = make_uchar4((l_bgr.x /2) + (pokus.x/2), (l_bgr.y / 2) + (pokus.y / 2), (l_bgr.z / 2) + (pokus.z / 2), (255/2) + (pokus.w / 2));
}

void cu_run_queerscale(CudaImg t_color_cuda_img, CudaImg t_alfa_cuda_img)
{
    cudaError_t l_cerr;

    // Grid creation, size of grid must be equal or greater than images
    int l_block_size = 16;
    dim3 l_blocks((t_color_cuda_img.m_size.x + l_block_size - 1) / l_block_size, (t_color_cuda_img.m_size.y + l_block_size - 1) / l_block_size);
    dim3 l_threads(l_block_size, l_block_size);
    kernel_queerscale << < l_blocks, l_threads >> > (t_color_cuda_img, t_alfa_cuda_img);

    if ((l_cerr = cudaGetLastError()) != cudaSuccess)
        printf("CUDA Error [%d] - '%s'\n", __LINE__, cudaGetErrorString(l_cerr));

    cudaDeviceSynchronize();
}

//-----------------------------------------------------------------------------------

__global__ void kernel_gayscale(CudaImg t_color_cuda_img, CudaImg t_alfa_cuda_img)
{
    //CUDA kontrola validního místa
    int l_y = blockDim.y * blockIdx.y + threadIdx.y;
    int l_x = blockDim.x * blockIdx.x + threadIdx.x;

    //Kdyžtak odchod
    if (l_y >= t_color_cuda_img.m_size.y) return;
    if (l_x >= t_color_cuda_img.m_size.x) return;

    // získej BGR pixel
    uchar3 l_bgr = t_color_cuda_img.at3(l_y, l_x);

    int rozdel_na_sedminy = t_color_cuda_img.m_size.y / 7;
    uchar4 pokus;

    if (l_y < rozdel_na_sedminy)
    {
        pokus.x = 111;
        pokus.y = 140;
        pokus.z = 7;
        pokus.w = 255;
    }
    else if (l_y < rozdel_na_sedminy * 2)
    {
        pokus.x = 169;
        pokus.y = 206;
        pokus.z = 37;
        pokus.w = 255;
    }
    else if (l_y < rozdel_na_sedminy * 3)
    {
        pokus.x = 193;
        pokus.y = 233;
        pokus.z = 152;
        pokus.w = 255;
    }
    else if (l_y < rozdel_na_sedminy * 4)
    {
        pokus.x = 255;
        pokus.y = 255;
        pokus.z = 255;
        pokus.w = 255;
    }
    else if (l_y < rozdel_na_sedminy * 5)
    {
        pokus.x = 226;
        pokus.y = 173;
        pokus.z = 123;
        pokus.w = 255;
    }
    else if (l_y < rozdel_na_sedminy * 6)
    {
        pokus.x = 203;
        pokus.y = 73;
        pokus.z = 80;
        pokus.w = 255;
    }
    else
    {
        pokus.x = 119;
        pokus.y = 26;
        pokus.z = 61;
        pokus.w = 255;
    }


    // uložíme nové hodnoty do ALFA obrázku
    t_alfa_cuda_img.at4(l_y, l_x) = make_uchar4((l_bgr.x / 2) + (pokus.x / 2), (l_bgr.y / 2) + (pokus.y / 2), (l_bgr.z / 2) + (pokus.z / 2), (255 / 2) + (pokus.w / 2));
}

void cu_run_gayscale(CudaImg t_color_cuda_img, CudaImg t_alfa_cuda_img)
{
    cudaError_t l_cerr;

    // Grid creation, size of grid must be equal or greater than images
    int l_block_size = 16;
    dim3 l_blocks((t_color_cuda_img.m_size.x + l_block_size - 1) / l_block_size, (t_color_cuda_img.m_size.y + l_block_size - 1) / l_block_size);
    dim3 l_threads(l_block_size, l_block_size);
    kernel_gayscale << < l_blocks, l_threads >> > (t_color_cuda_img, t_alfa_cuda_img);

    if ((l_cerr = cudaGetLastError()) != cudaSuccess)
        printf("CUDA Error [%d] - '%s'\n", __LINE__, cudaGetErrorString(l_cerr));

    cudaDeviceSynchronize();
}

//-----------------------------------------------------------------------------------

__global__ void kernel_lesbascale(CudaImg t_color_cuda_img, CudaImg t_alfa_cuda_img)
{
    //CUDA kontrola validního místa
    int l_y = blockDim.y * blockIdx.y + threadIdx.y;
    int l_x = blockDim.x * blockIdx.x + threadIdx.x;

    //Kdyžtak odchod
    if (l_y >= t_color_cuda_img.m_size.y) return;
    if (l_x >= t_color_cuda_img.m_size.x) return;

    // získej BGR pixel
    uchar3 l_bgr = t_color_cuda_img.at3(l_y, l_x);

    int rozdel_na_petiny = t_color_cuda_img.m_size.y / 5;
    uchar4 pokus;

    if (l_y < rozdel_na_petiny)
    {
        pokus.x = 0;
        pokus.y = 45;
        pokus.z = 213;
        pokus.w = 255;
    }
    else if (l_y < rozdel_na_petiny * 2)
    {
        pokus.x = 86;
        pokus.y = 154;
        pokus.z = 255;
        pokus.w = 255;
    }
    else if (l_y < rozdel_na_petiny * 3)
    {
        pokus.x = 255;
        pokus.y = 255;
        pokus.z = 255;
        pokus.w = 255;
    }
    else if (l_y < rozdel_na_petiny * 4)
    {
        pokus.x = 164;
        pokus.y = 98;
        pokus.z = 211;
        pokus.w = 255;
    }
    else
    {
        pokus.x = 98;
        pokus.y = 2;
        pokus.z = 163;
        pokus.w = 255;
    }
  
    // uložíme nové hodnoty do ALFA obrázku
    t_alfa_cuda_img.at4(l_y, l_x) = make_uchar4((l_bgr.x / 2) + (pokus.x / 2), (l_bgr.y / 2) + (pokus.y / 2), (l_bgr.z / 2) + (pokus.z / 2), (255 / 2) + (pokus.w / 2));
}

void cu_run_lesbascale(CudaImg t_color_cuda_img, CudaImg t_alfa_cuda_img)
{
    cudaError_t l_cerr;

    // Grid creation, size of grid must be equal or greater than images
    int l_block_size = 16;
    dim3 l_blocks((t_color_cuda_img.m_size.x + l_block_size - 1) / l_block_size, (t_color_cuda_img.m_size.y + l_block_size - 1) / l_block_size);
    dim3 l_threads(l_block_size, l_block_size);
    kernel_lesbascale << < l_blocks, l_threads >> > (t_color_cuda_img, t_alfa_cuda_img);

    if ((l_cerr = cudaGetLastError()) != cudaSuccess)
        printf("CUDA Error [%d] - '%s'\n", __LINE__, cudaGetErrorString(l_cerr));

    cudaDeviceSynchronize();
}

//-----------------------------------------------------------------------------------

__global__ void kernel_biscale(CudaImg t_color_cuda_img, CudaImg t_alfa_cuda_img)
{
    //CUDA kontrola validního místa
    int l_y = blockDim.y * blockIdx.y + threadIdx.y;
    int l_x = blockDim.x * blockIdx.x + threadIdx.x;

    //Kdyžtak odchod
    if (l_y >= t_color_cuda_img.m_size.y) return;
    if (l_x >= t_color_cuda_img.m_size.x) return;

    // získej BGR pixel
    uchar3 l_bgr = t_color_cuda_img.at3(l_y, l_x);

    int rozdel = t_color_cuda_img.m_size.y;
    uchar4 pokus;

    if (l_y < rozdel * 0.4f)
    {
        pokus.x = 112;
        pokus.y = 2;
        pokus.z = 214;
        pokus.w = 255;
    }
    else if (l_y < rozdel * 0.6f) 
    {
        pokus.x = 150;
        pokus.y = 79;
        pokus.z = 155;
        pokus.w = 255;
    }
    else 
    {
        pokus.x = 168;
        pokus.y = 56;
        pokus.z = 0;
        pokus.w = 255;
    }

    // uložíme nové hodnoty do ALFA obrázku
    t_alfa_cuda_img.at4(l_y, l_x) = make_uchar4((l_bgr.x / 2) + (pokus.x / 2), (l_bgr.y / 2) + (pokus.y / 2), (l_bgr.z / 2) + (pokus.z / 2), (255 / 2) + (pokus.w / 2));
}

void cu_run_biscale(CudaImg t_color_cuda_img, CudaImg t_alfa_cuda_img)
{
    cudaError_t l_cerr;

    // Grid creation, size of grid must be equal or greater than images
    int l_block_size = 16;
    dim3 l_blocks((t_color_cuda_img.m_size.x + l_block_size - 1) / l_block_size, (t_color_cuda_img.m_size.y + l_block_size - 1) / l_block_size);
    dim3 l_threads(l_block_size, l_block_size);
    kernel_biscale << < l_blocks, l_threads >> > (t_color_cuda_img, t_alfa_cuda_img);

    if ((l_cerr = cudaGetLastError()) != cudaSuccess)
        printf("CUDA Error [%d] - '%s'\n", __LINE__, cudaGetErrorString(l_cerr));

    cudaDeviceSynchronize();
}

//-----------------------------------------------------------------------------------

__global__ void kernel_neapolitanscale(CudaImg t_color_cuda_img, CudaImg t_alfa_cuda_img)
{
    //CUDA kontrola validního místa
    int l_y = blockDim.y * blockIdx.y + threadIdx.y;
    int l_x = blockDim.x * blockIdx.x + threadIdx.x;

    //Kdyžtak odchod
    if (l_y >= t_color_cuda_img.m_size.y) return;
    if (l_x >= t_color_cuda_img.m_size.x) return;

    // získej BGR pixel
    uchar3 l_bgr = t_color_cuda_img.at3(l_y, l_x);

    int sirka = t_color_cuda_img.m_size.x;
    int x_tretina = sirka / 3;

    uchar4 pokus;

    if (l_x < x_tretina)
    {
        pokus.x = 229;
        pokus.y = 242;
        pokus.z = 255;
        pokus.w = 255;
    }
    else if (l_x < x_tretina * 2)
    {
        pokus.x = 195;
        pokus.y = 195;
        pokus.z = 247;
        pokus.w = 255;
    }
    else
    {
        pokus.x = 96;
        pokus.y = 122;
        pokus.z = 179;
        pokus.w = 255;
    }

    // uložíme nové hodnoty do ALFA obrázku
    t_alfa_cuda_img.at4(l_y, l_x) = make_uchar4(
        (l_bgr.x / 2) + (pokus.x / 2),
        (l_bgr.y / 2) + (pokus.y / 2),
        (l_bgr.z / 2) + (pokus.z / 2),
        (255 / 2) + (pokus.w / 2)
    );
}

void cu_run_neapolitanscale(CudaImg t_color_cuda_img, CudaImg t_alfa_cuda_img)
{
    cudaError_t l_cerr;

    // Grid creation, size of grid must be equal or greater than images
    int l_block_size = 16;
    dim3 l_blocks((t_color_cuda_img.m_size.x + l_block_size - 1) / l_block_size, (t_color_cuda_img.m_size.y + l_block_size - 1) / l_block_size);
    dim3 l_threads(l_block_size, l_block_size);
    kernel_neapolitanscale << < l_blocks, l_threads >> > (t_color_cuda_img, t_alfa_cuda_img);

    if ((l_cerr = cudaGetLastError()) != cudaSuccess)
        printf("CUDA Error [%d] - '%s'\n", __LINE__, cudaGetErrorString(l_cerr));

    cudaDeviceSynchronize();
}

//-----------------------------------------------------------------------------------

__global__ void kernel_transscale(CudaImg t_color_cuda_img, CudaImg t_alfa_cuda_img)
{
    //CUDA kontrola validního místa
    int l_y = blockDim.y * blockIdx.y + threadIdx.y;
    int l_x = blockDim.x * blockIdx.x + threadIdx.x;

    //Kdyžtak odchod
    if (l_y >= t_color_cuda_img.m_size.y) return;
    if (l_x >= t_color_cuda_img.m_size.x) return;

    // získej BGR pixel
    uchar3 l_bgr = t_color_cuda_img.at3(l_y, l_x);

    int rozdel_na_petiny = t_color_cuda_img.m_size.y / 5;
    uchar4 pokus;

    if (l_y < rozdel_na_petiny)
    {
        pokus.x = 250;
        pokus.y = 206;
        pokus.z = 91;
        pokus.w = 255;
    }
    else if (l_y < rozdel_na_petiny * 2)
    {
        pokus.x = 184;
        pokus.y = 169;
        pokus.z = 245;
        pokus.w = 255;
    }
    else if (l_y < rozdel_na_petiny * 3)
    {
        pokus.x = 255;
        pokus.y = 255;
        pokus.z = 255;
        pokus.w = 255;
    }
    else if (l_y < rozdel_na_petiny * 4)
    {
        pokus.x = 184;
        pokus.y = 169;
        pokus.z = 245;
        pokus.w = 255;
    }
    else
    {
        pokus.x = 250;
        pokus.y = 206;
        pokus.z = 91;
        pokus.w = 255;
    }

    // uložíme nové hodnoty do ALFA obrázku
    t_alfa_cuda_img.at4(l_y, l_x) = make_uchar4((l_bgr.x / 2) + (pokus.x / 2), (l_bgr.y / 2) + (pokus.y / 2), (l_bgr.z / 2) + (pokus.z / 2), (255 / 2) + (pokus.w / 2));
}

void cu_run_transscale(CudaImg t_color_cuda_img, CudaImg t_alfa_cuda_img)
{
    cudaError_t l_cerr;

    // Grid creation, size of grid must be equal or greater than images
    int l_block_size = 16;
    dim3 l_blocks((t_color_cuda_img.m_size.x + l_block_size - 1) / l_block_size, (t_color_cuda_img.m_size.y + l_block_size - 1) / l_block_size);
    dim3 l_threads(l_block_size, l_block_size);
    kernel_transscale << < l_blocks, l_threads >> > (t_color_cuda_img, t_alfa_cuda_img);

    if ((l_cerr = cudaGetLastError()) != cudaSuccess)
        printf("CUDA Error [%d] - '%s'\n", __LINE__, cudaGetErrorString(l_cerr));

    cudaDeviceSynchronize();
}

