
This is a Image Preprocessing Program. Before sending the images for ML training, we pre-process them.

Steps of pre-processing include:
1. Color Conversion: Convert images from RGB to Grayscale (nppiRGBToGray).
2. Resizing: Scale all images to a uniform resolution (nppiResizeBatch).
3. Normalization: Use arithmetic primitives to scale pixel values between 0.0 and 1.0 and (nppiMulC or nppiDivC).

to build: 
    bash build.sh

I randomly downloaded 30 images from https://github.com/EliSchwartz/imagenet-sample-images/blob/master/gallery.md. These images are in the ./inputs directory. The processed results of these 30 minages are in .outputs directory.

to run:
    bash run.sh
    or
    ./imgPP -inputD ./inputs -outputD ./outputs -files f1.jpeg,f2.jpeg,...
    
    by default, input and output directories are current directory (.). 
    
    If -files is not specified, the program will enumerate all .jpeg and .jpg files in the input directory as input files.

    