#pragma once
#include <opencv2/core/mat.hpp>

// Structure definition for exchanging data between Host and Device
struct CudaImg
{
    uint3 m_size;             // size of picture
    union {
        void* m_p_void;       // data of picture
        uchar1* m_p_uchar1;   // data of picture
        uchar3* m_p_uchar3;   // data of picture
        uchar4* m_p_uchar4;   // data of picture
    };

    //------------{ AT }------------

    __host__ __device__ uchar1& at1(int y, int x){
        return m_p_uchar1[y * m_size.x + x];
    }

    __host__ __device__ uchar3& at3(int y, int x){
        return m_p_uchar3[y * m_size.x + x];
    }

    __host__ __device__ uchar4& at4(int y, int x){
        return m_p_uchar4[y * m_size.x + x];
    }

    //------------{ KONSTRUKTOR }------------

    CudaImg(cv::Mat &obrazek) {
        m_size.x = obrazek.size().width;
        m_size.y = obrazek.size().height;

        switch (obrazek.type()) {

        case CV_8U:
            m_p_uchar1 = (uchar1*)obrazek.data;
            break;

        case CV_8UC3:
            m_p_uchar3 = (uchar3*)obrazek.data;
            break;

        case CV_8UC4:
            m_p_uchar4 = (uchar4*)obrazek.data;
            break;

        }
    }
};

