#include <cuda_runtime.h>
#include <npp.h>
#include <nppi_geometry_transforms.h>  
#include <nppi_color_conversion.h>     
#include <nppi_data_exchange_and_initialization.h>
#include <vector>
#include <string>
#include <iostream>
#include <sstream>
#include <filesystem>
#include <algorithm>

namespace fs = std::filesystem;

// Include stb_image for file I/O
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#define BATCH_SIZE 10

// Structure to hold image data on the CPU
struct HostImage
{
    unsigned char *pData; // 8-bit RGB pixels from file
    float *pFloatData;    // 32-bit Normalized pixels from GPU
    int width, height, channels;
    std::string filename;
};

/**
 * NPP Pipeline: Upload -> RGB to Gray -> Batch Resize -> Normalize -> Download
 */
void processImages(std::vector<HostImage> &batch, int targetW, int targetH)
{
    int batchSize = batch.size();
    if (batchSize == 0)
        return;

    // Vectors to track device pointers and steps (pitches)
    std::vector<Npp8u *> d_src(batchSize), d_gray(batchSize), d_resized(batchSize);
    std::vector<Npp32f *> d_norm(batchSize);
    std::vector<int> srcStep(batchSize), grayStep(batchSize), resStep(batchSize), normStep(batchSize);

    // ALLOCATION & UPLOAD
    for (int i = 0; i < batchSize; ++i)
    {
        // Source RGB (3-channel)
        d_src[i] = nppiMalloc_8u_C3(batch[i].width, batch[i].height, &srcStep[i]);
        cudaMemcpy2D(d_src[i], srcStep[i], batch[i].pData, batch[i].width * 3,
                     batch[i].width * 3, batch[i].height, cudaMemcpyHostToDevice);

        // Intermediate Gray & Resized (1-channel)
        d_gray[i] = nppiMalloc_8u_C1(batch[i].width, batch[i].height, &grayStep[i]);
        d_resized[i] = nppiMalloc_8u_C1(targetW, targetH, &resStep[i]);

        // Final Normalized (1-channel Float)
        d_norm[i] = nppiMalloc_32f_C1(targetW, targetH, &normStep[i]);
    }

    // STAGE 1: RGB TO GRAY (Point-wise)
    for (int i = 0; i < batchSize; ++i)
    {
        NppiSize size = {batch[i].width, batch[i].height};
        nppiRGBToGray_8u_C3C1R(d_src[i], srcStep[i], d_gray[i], grayStep[i], size);
    }

    // STAGE 2: BATCH RESIZE
    // Create a vector of the CXR type 
    std::vector<NppiResizeBatchCXR> h_desc(batchSize);
    for (int i = 0; i < batchSize; ++i)
    {
        h_desc[i].pSrc = d_gray[i];
        h_desc[i].nSrcStep = grayStep[i];
        h_desc[i].pDst = d_resized[i];
        h_desc[i].nDstStep = resStep[i];
    }

    // Allocate and copy to Device
    NppiResizeBatchCXR *d_desc;
    cudaMalloc(&d_desc, batchSize * sizeof(NppiResizeBatchCXR));
    cudaMemcpy(d_desc, h_desc.data(), batchSize * sizeof(NppiResizeBatchCXR), cudaMemcpyHostToDevice);

    // Define the Global ROI parameters  
    NppiSize srcSize = {batch[0].width, batch[0].height};
    NppiRect srcROI = {0, 0, batch[0].width, batch[0].height};
    NppiSize dstSize = {targetW, targetH};
    NppiRect dstROI = {0, 0, targetW, targetH};

    nppiResizeBatch_8u_C1R(srcSize, srcROI, dstSize, dstROI,
                           NPPI_INTER_LINEAR, d_desc, batchSize);

    // STAGE 3: CONVERT & NORMALIZE
    for (int i = 0; i < batchSize; ++i)
    {
        nppiConvert_8u32f_C1R(d_resized[i], resStep[i], d_norm[i], normStep[i], dstSize);
        nppiDivC_32f_C1IR(255.0f, d_norm[i], normStep[i], dstSize);
    }

    // 5. DOWNLOAD RESULTS & CLEANUP DEVICE MEMORY
    for (int i = 0; i < batchSize; ++i)
    {
        batch[i].pFloatData = (float *)malloc(targetW * targetH * sizeof(float));
        cudaMemcpy2D(batch[i].pFloatData, targetW * sizeof(float),
                     d_norm[i], normStep[i],
                     targetW * sizeof(float), targetH, cudaMemcpyDeviceToHost);

        // Free device pointers
        nppiFree(d_src[i]);
        nppiFree(d_gray[i]);
        nppiFree(d_resized[i]);
        nppiFree(d_norm[i]);
    }
    cudaFree(d_desc);
}

void processBatch(std::vector<HostImage> &batch, int targetW, int targetH, std::string outputDir)
{
    processImages(batch, targetW, targetH);
    // Save results (Converting float [0,1] back to 8-bit for viewing)
    for (size_t i = 0; i < batch.size(); ++i)
    {
        unsigned char *out = (unsigned char *)malloc(targetW * targetH);
        for (int j = 0; j < targetW * targetH; ++j)
        {
            out[j] = (unsigned char)(batch[i].pFloatData[j] * 255.0f);
        }

        std::string outName = "o_" + batch[i].filename;
        fs::path fullPath = fs::path(outputDir) / outName.c_str();
        stbi_write_jpg(fullPath.c_str(), targetW, targetH, 1, out, 90);
        std::cout << "Output to:" << outName << std::endl;

        // Final cleanup of host-allocated memory
        stbi_image_free(batch[i].pData);
        free(batch[i].pFloatData);
        free(out);
    }
}

struct AppConfig
{
    std::string inputDir = ".";
    std::string outputDir = ".";
    std::vector<std::string> fileList;
};

AppConfig parseArgs(int argc, char *argv[])
{
    AppConfig config;

    for (int i = 1; i < argc; ++i)
    {
        std::string arg = argv[i];

        if (arg == "-inputD" && i + 1 < argc)
        {
            config.inputDir = argv[++i];
        }
        else if (arg == "-outputD" && i + 1 < argc)
        {
            config.outputDir = argv[++i];
        }
        else if (arg == "-files" && i + 1 < argc)
        {
            std::string filesStr = argv[++i];
            std::stringstream ss(filesStr);
            std::string item;
            // Split by comma
            while (std::getline(ss, item, ','))
            {
                if (!item.empty())
                    config.fileList.push_back(item);
            }
        }
    }
    return config;
}


std::vector<std::string> getJpegFiles(const std::string &directoryPath)
{
    std::vector<std::string> jpegFiles;

    try
    {
        if (fs::exists(directoryPath) && fs::is_directory(directoryPath))
        {
            for (const auto &entry : fs::directory_iterator(directoryPath))
            {
                // Check if it's a regular file
                if (fs::is_regular_file(entry))
                {
                    std::string ext = entry.path().extension().string();

                    // Convert extension to lowercase for robust matching (.JPEG vs .jpeg)
                    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);

                    if (ext == ".jpeg" || ext == ".jpg")
                    {
                        // Use .filename() to get just "image.jpg"
                        // or .string() for the full path "./input/image.jpg"
                        jpegFiles.push_back(entry.path().filename().string());
                    }
                }
            }
        }
    }
    catch (const fs::filesystem_error &e)
    {
        std::cerr << "Error accessing directory: " << e.what() << std::endl;
    }

    return jpegFiles;
}

int main(int argc, char *argv[])
{
        AppConfig config = parseArgs(argc, argv);

        std::vector<std::string> fileList;

        if (!config.fileList.empty())
        {
            fileList = config.fileList;
        }
        else
        {
            fileList = getJpegFiles(config.inputDir);
        }

        std::cout << "Input Directory:" << config.inputDir << std::endl;
        std::cout << "Output Directory:" << config.outputDir << std::endl;
        std::cout << "Iput File Names:" << std::endl;
        for (const auto &f : fileList)
        {
            std::cout << f << std::endl;
        }

        std::vector<fs::path> inputFiles;

        for (const auto &f : fileList)
        {
            fs::path fullPath = fs::path(config.inputDir) / f;
            inputFiles.push_back(fullPath);
        }

        std::vector<HostImage> batch;
        int tW = 224, tH = 224;

        // Load images into batch
        for (const auto &f : inputFiles)
        {
            HostImage img;
            img.pData = stbi_load(f.c_str(), &img.width, &img.height, &img.channels, 3);
            if (img.pData)
            {
                img.filename = f.filename();
                img.pFloatData = nullptr;
                batch.push_back(img);
                // limit batch size so that we will not run out of memory
                if (batch.size() == BATCH_SIZE)
                {
                    // Run the NPP GPU Pipeline
                    processBatch(batch, tW, tH, config.outputDir);
                    // reset
                    batch.clear();
                }
            }
            else
            {
                std::cerr << "Failed to load: " << f << std::endl;
            }
        }

        // Run the NPP GPU Pipeline
        if (!batch.empty())
        {
            processBatch(batch, tW, tH, config.outputDir);
        }

        std::cout << "Processing complete. Check directory for output files." << std::endl;
        return 0;
    }