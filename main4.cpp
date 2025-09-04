#include <stdio.h>
#include <cuda_device_runtime_api.h>
#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>
#include "uni_mem_allocator.h"
#include "cuda_img.h"

namespace cv {
}

// Function prototype from .cu file
void cu_run_grayscale(CudaImg t_bgr_cuda_img, CudaImg t_bw_cuda_img);
void cu_run_gayscale(CudaImg t_bgr_cuda_img, CudaImg t_alfa_cuda_img);
void cu_run_lesbascale(CudaImg t_bgr_cuda_img, CudaImg t_alfa_cuda_img);
void cu_run_queerscale(CudaImg t_bgr_cuda_img, CudaImg t_alfa_cuda_img);
void cu_run_biscale(CudaImg t_bgr_cuda_img, CudaImg t_alfa_cuda_img);
void cu_run_neapolitanscale(CudaImg t_bgr_cuda_img, CudaImg t_alfa_cuda_img);
void cu_run_transscale(CudaImg t_bgr_cuda_img, CudaImg t_alfa_cuda_img);


int main(int t_numarg, char** t_arg)
{
    // Uniform Memory allocator for Mat
    UniformAllocator allocator;
    cv::Mat::setDefaultAllocator(&allocator);

    //pridavam obrazek misto argumentu -> DEFAULTNI CESTA! MUSI SE PREPSAT!!
    char img_cesta[255] = "C:\\Users\\lucka\\Desktop\\spektrum\\fotky\\obrazek.png";

    //nacteni obrazku
    cv::Mat l_bgr_cv_img = cv::imread(img_cesta, cv::IMREAD_COLOR); // CV_LOAD_IMAGE_COLOR );
    cv::resize(l_bgr_cv_img, l_bgr_cv_img, cv::Size(l_bgr_cv_img.cols *2 , l_bgr_cv_img.rows*2)); //resize tady existuje <3


    //nacetl se?
    if (!l_bgr_cv_img.data)
    {
        printf("Unable to read file '%s'\n", img_cesta);
        return 1;
    }

    //vytvoreni "prazdneho" obrazku
    cv::Mat l_bw_cv_img(l_bgr_cv_img.size(), CV_8U);
    cv::Mat l_alfa_gay_cv_img(l_bgr_cv_img.size(), CV_8UC4);
    cv::Mat l_alfa_lesba_cv_img(l_bgr_cv_img.size(), CV_8UC4);
    cv::Mat l_alfa_queer_cv_img(l_bgr_cv_img.size(), CV_8UC4);
    cv::Mat l_alfa_bi_cv_img(l_bgr_cv_img.size(), CV_8UC4);
    cv::Mat l_alfa_neapolitan_cv_img(l_bgr_cv_img.size(), CV_8UC4);
    cv::Mat l_alfa_trans_cv_img(l_bgr_cv_img.size(), CV_8UC4);


    CudaImg l_bw_cuda_img(l_bw_cv_img);     // BW
	CudaImg l_bgr_cuda_img(l_bgr_cv_img);   // BGR
    CudaImg l_alfa_gay_cuda_img(l_alfa_gay_cv_img); // BGRA
    CudaImg l_alfa_lesba_cuda_img(l_alfa_lesba_cv_img); // BGRA
	CudaImg l_alfa_queer_cuda_img(l_alfa_queer_cv_img); // BGRA
    CudaImg l_alfa_bi_cuda_img(l_alfa_bi_cv_img); // BGRA
    CudaImg l_alfa_neapolitan_cuda_img(l_alfa_neapolitan_cv_img); // BGRA
    CudaImg l_alfa_trans_cuda_img(l_alfa_trans_cv_img); // BGRA


    
    // Function calling from .cu file
    cu_run_grayscale(l_bgr_cuda_img, l_bw_cuda_img);
	cu_run_gayscale(l_bgr_cuda_img, l_alfa_gay_cuda_img);
	cu_run_lesbascale(l_bgr_cuda_img, l_alfa_lesba_cuda_img);
	cu_run_queerscale(l_bgr_cuda_img, l_alfa_queer_cuda_img);
    cu_run_biscale(l_bgr_cuda_img, l_alfa_bi_cuda_img);
    cu_run_neapolitanscale(l_bgr_cuda_img, l_alfa_neapolitan_cuda_img);
    cu_run_transscale(l_bgr_cuda_img, l_alfa_trans_cuda_img);


    //pokus o vypis v HOST
    uchar3 pokus3 = l_bgr_cuda_img.at3(0, 0);
    printf("B: %d, G: %d, R: %d\n", (int)pokus3.x, (int)pokus3.y, (int)pokus3.z);
    cv::resize(l_alfa_gay_cv_img, l_alfa_gay_cv_img, cv::Size(l_bgr_cv_img.cols / 2, l_bgr_cv_img.rows / 2));
    cv::resize(l_alfa_lesba_cv_img, l_alfa_lesba_cv_img, cv::Size(l_bgr_cv_img.cols / 2, l_bgr_cv_img.rows / 2)); 
    cv::resize(l_alfa_queer_cv_img, l_alfa_queer_cv_img, cv::Size(l_bgr_cv_img.cols / 2, l_bgr_cv_img.rows / 2));
    cv::resize(l_alfa_bi_cv_img, l_alfa_bi_cv_img, cv::Size(l_bgr_cv_img.cols / 2, l_bgr_cv_img.rows / 2)); 
    cv::resize(l_alfa_neapolitan_cv_img, l_alfa_neapolitan_cv_img, cv::Size(l_bgr_cv_img.cols / 2, l_bgr_cv_img.rows / 2)); 
    cv::resize(l_alfa_trans_cv_img, l_alfa_trans_cv_img, cv::Size(l_bgr_cv_img.cols / 2, l_bgr_cv_img.rows / 2));
 
    //Vytvoreni okna
    
    //cv::imshow("Color", l_bgr_cv_img);
    //cv::imshow("GrayScale", l_bw_cv_img);
    //cv::imshow("GayScale", l_alfa_gay_cv_img);
    //cv::imshow("LesbaScale", l_alfa_lesba_cv_img);
    //cv::imshow("QueerScale", l_alfa_queer_cv_img);
    //cv::imshow("BiScale", l_alfa_bi_cv_img);
    //cv::imshow("NeapolitanScale", l_alfa_neapolitan_cv_img);
    //cv::imshow("TransScale", l_alfa_trans_cv_img);

    //ulozeni 

    cv::imwrite("C:\\Users\\lucka\\Desktop\\spektrum\\gray.png", l_bw_cv_img);
    cv::imwrite("C:\\Users\\lucka\\Desktop\\spektrum\\gay.png", l_alfa_gay_cv_img);
    cv::imwrite("C:\\Users\\lucka\\Desktop\\spektrum\\lesba.png", l_alfa_lesba_cv_img);
    cv::imwrite("C:\\Users\\lucka\\Desktop\\spektrum\\queer.png", l_alfa_queer_cv_img);
    cv::imwrite("C:\\Users\\lucka\\Desktop\\spektrum\\bi.png", l_alfa_bi_cv_img);
    cv::imwrite("C:\\Users\\lucka\\Desktop\\spektrum\\neo.png", l_alfa_neapolitan_cv_img);
    cv::imwrite("C:\\Users\\lucka\\Desktop\\spektrum\\trans.png", l_alfa_trans_cv_img);

    cv::waitKey(0);
}

