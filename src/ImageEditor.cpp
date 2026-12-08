#include <vector>
#include <iostream>
#include <fstream>
#include <cstdlib>
#include <string>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <queue>

using namespace std;

void grayscale(vector<int> &originalPixels)
{
    int size = originalPixels.size();
    int *pixels = originalPixels.data();
    
    #pragma acc parallel loop copy(pixels[0:size])
    for (int i = 0; i < size; i += 3)
    {
        int total = 0;
        total += pixels[i];
        total += pixels[i + 1];
        total += pixels[i + 2];

        int average = total / 3;

        pixels[i] = average;
        pixels[i + 1] = average;
        pixels[i + 2] = average;
    }
}

void invert(vector<int> &originalPixels)
{
    int size = originalPixels.size();
    int *pixels = originalPixels.data();
    
    #pragma acc parallel loop copy(pixels[0:size])
    for (int i = 0; i < size; i ++)
    {
        pixels[i] = 255 - pixels[i];
    }
}

void blur(vector<int> &originalPixels, int height, int width, bool smooth = false, int strength = 1)
{
    // Variables
    int rAvg, gAvg, bAvg, pixelsChecked;
    int curX, curY, newX, newY, pos, weight;

    vector<int> pixelsCopy = originalPixels; // Creates a copy of the pixels so not to overwrite values it will need to check later

    // Checks for negative strength input
    if(strength < 0)
        strength = 0;

    // Extract raw pointers and get vector information
    int* pixPtr = originalPixels.data();
    int* cpyPtr = pixelsCopy.data();
    int size = originalPixels.size();

    // Loops through all the pixels
    #pragma acc parallel loop copyin(cpyPtr[0:size]) copyout(pixPtr[0:size]) private(rAvg, gAvg, bAvg, pixelsChecked, curY, curX, newX, newY, pos, weight)
    for (int i = 0; i < size; i += 3)
    {
        rAvg = 0;
        gAvg = 0;
        bAvg = 0;
        pixelsChecked = 0;

        curY = (i / 3) / width;
        curX = (i / 3) - curY * width;

        for(int y = -strength; y <= strength; y++) // Calculate the averages of an area of pixels (the size is determined by strength)
        {
            newY = curY + y;
            if(newY >= 0 && newY < height)
            {
                for(int x = -strength; x <= strength; x++)
                {
                    newX = curX + x;
                    if(newX >= 0 && newX < width)
                    {
                        // Calculate where in the vector to check
                        pos = (newY * width + newX) * 3;

                        // Check if performing a smooth blur
                        if(smooth)
                            weight = ((strength * 2) - (abs(x) + abs(y))) + 1;
                        else
                            weight = 1;

                        // Add to the averages, more with weight
                        rAvg += cpyPtr[pos] * weight;
                        gAvg += cpyPtr[pos + 1] * weight;
                        bAvg += cpyPtr[pos + 2] * weight;
                        pixelsChecked += weight;
                    }
                }
            }
        }
        // Calculate the averages
        rAvg /= pixelsChecked;
        gAvg /= pixelsChecked;
        bAvg /= pixelsChecked;

        // Set the pixel's rgb values
        pixPtr[i] = rAvg;
        pixPtr[i + 1] = gAvg;
        pixPtr[i + 2] = bAvg;
    }
}

void noise(vector<int> &originalPixels, int strength)
{
    int size = originalPixels.size();
    int *pixels = originalPixels.data();
    
    #pragma acc parallel loop copy(pixels[0:size])
    for (int i = 0; i < size; i++)
    {
        int positiveOrNegative = rand() % 2;
        if(positiveOrNegative == 0)
        {
            pixels[i] = min(pixels[i] + (rand() % strength), 255);
        }
        else
        {
            pixels[i] = max(pixels[i] - (rand() % strength), 0);
        }
        
    }
}


void blur2(vector<int> &originalPixels, int width)
{
    vector<int> copy = originalPixels; 

    //width = height; //height and width were swapped
    int blurSize = 3;
    int count = 1;
    int size = originalPixels.size();
    int* copyPtr = copy.data();
    int *pixels = originalPixels.data();
    
    #pragma acc parallel loop copy(pixels[0:size])
    for (int i = 0; i < size; i += blurSize)
    {
        int rAvg = 0;
        int gAvg = 0;
        int bAvg = 0;
        count = 1;
        for(int x = 0; x < blurSize; x++) // Calculate the averages
        {
            if(x % 3 == 0)
            {   
                rAvg += pixels[i];
                if(i + 3 < size){
                    rAvg += pixels[i + 3]; //right
                    count++;
                }
                if(i - 3 >= 0){
                    rAvg += pixels[i-3]; //left
                    count++;
                }
                if(i - (width * 3) >= 0){
                    rAvg += pixels[i - (width * 3)]; //up
                    count++;
                }
                if(i + (width * 3) < size){
                    rAvg += pixels[i + (width * 3)]; //below
                    count++;
                }
                if(i - (width * 3) - 3 >= 0){
                    rAvg += pixels[i - (width * 3) - 3]; // up left
                    count++;
                }
                if(i - (width * 3) + 3 >= 0){
                    rAvg += pixels[i - (width * 3) + 3]; // up right
                    count++;
                }
                if(i + (width * 3) - 3 < size){
                    rAvg += pixels[i + (width * 3) - 3]; // down left
                    count++;
                }
                if(i + (width * 3) + 3 < size){
                    rAvg += pixels[i + (width * 3) + 3]; // down right
                    count++;
                }

            }
            if(x % 3 == 1)
            {
                gAvg += pixels[i + 1];
                if(i + 3 < size){
                    gAvg += pixels[i + 3 + 1]; //right
                }
                if(i - 3 >= 0){
                    gAvg += pixels[i-3 + 1]; //left
                }
                if(i - (width * 3) >= 0){
                    gAvg += pixels[i - (width * 3) + 1]; //up
                }
                if(i + (width * 3) < size){
                    gAvg += pixels[i + (width * 3) + 1]; //below
                }
                if(i - (width * 3) - 3 >= 0){
                    gAvg += pixels[i - (width * 3) - 3 + 1]; // up left
                }
                if(i - (width * 3) + 3 >= 0){
                    gAvg += pixels[i - (width * 3) + 3 + 1]; // up right
                }
                if(i + (width * 3) - 3 < size){
                    gAvg += pixels[i + (width * 3) - 3 + 1]; // down left
                }
                if(i + (width * 3) + 3 < size){
                    gAvg += pixels[i + (width * 3) + 3 + 1]; // down right
                }
            }
            if(x % 3 == 2)
            {
                bAvg += pixels[i + 2];
                if(i + 3 < size){
                    bAvg += pixels[i + 3 + 2]; //right
                }
                if(i - 3 >= 0){
                    bAvg += pixels[i-3 + 2]; //left
                }
                if(i - (width * 3) >= 0){
                    bAvg += pixels[i - (width * 3) + 2]; //up
                }
                if(i + (width * 3) < size){
                    bAvg += pixels[i + (width * 3) + 2]; //below
                }
                if(i - (width * 3) - 3 >= 0){
                    bAvg += pixels[i - (width * 3) - 3 + 2]; // up left
                }
                if(i - (width * 3) + 3 >= 0){
                    bAvg += pixels[i - (width * 3) + 3 + 2]; // up right
                }
                if(i + (width * 3) - 3 < size){
                    bAvg += pixels[i + (width * 3) - 3 + 2]; // down left
                }
                if(i + (width * 3) + 3 < size){
                    bAvg += pixels[i + (width * 3) + 3 + 2]; // down right
                }
            }
        }

        // rAvg = rAvg / (blurSize / 3);
        // gAvg = gAvg / (blurSize / 3);
        // bAvg = bAvg / (blurSize / 3);

        // rAvg = rAvg / count;
        // gAvg = gAvg / count;
        // bAvg = bAvg / count;

        copyPtr[i] = rAvg / count;
        copyPtr[i + 1] = gAvg / count;
        copyPtr[i + 2] = bAvg / count;

    }

    originalPixels = copy; //copy over vector

}

void pixelMax(vector<int> &originalPixels){
    int size = originalPixels.size();
    int *pixels = originalPixels.data();
    
    #pragma acc parallel loop copy(pixels[0:size])
    for(int i = 0; i < size; i += 3){\
        int tempRGB = 0;
        if(pixels[i] >= pixels[i+1]){
            int tempRGB = pixels[i]; //red is highest
        }
        else{
            tempRGB = pixels[i + 1]; //green is highest
        }
        if(tempRGB <= pixels[i+2]){
            tempRGB = pixels[i+2]; //blue is highest
        }

        if(pixels[i] != tempRGB){
            pixels[i] = 0;
        }
        else{
            //pixels[i] = 255;
        }
        if(pixels[i+1] != tempRGB){
            pixels[i+1] = 0;
        }
        else{
            //pixels[i+1] = 255;
        }
        if(pixels[i+2] != tempRGB){
            pixels[i+2] = 0;
        }
        else{
            //pixels[i+2] = 255;
        }
    }
}

void sepia(vector<int> &originalPixels)
{
    int size = originalPixels.size();
    int *pixels = originalPixels.data();

    #pragma acc parallel loop copy (pixels[0:size])
    for (int i = 0; i < size; i+= 3)
    {
        int r = pixels[i];
        int g = pixels[i+1];
        int b = pixels[i+2];

        //rgb val calc // https://www.w3.org/TR/filter-effects-1/#sepiaEquivalent
        int nr = 0.393 * r + 0.769 * g + 0.189 * b;
        int ng = 0.349 * r + 0.686 * g + 0.168 * b;
        int nb = 0.272 * r + 0.534 * g + 0.131 * b;

        //limiting
        if (nr > 255) nr = 255;
        if (ng > 255) ng = 255;
        if (nb > 255) nb = 255;
        //update
        pixels[i] = nr;
        pixels[i+1] = ng;
        pixels[i+2] = nb;

    }

}

void fractal(vector<int> &originalPixels, int width, int height, int fractalPreset)
{
    // calculate the total number of color values in the image (3 per pixel for RGB)
    int totalElements = width * height * 3;
    vector<int> outputPixels(totalElements, 0);

    int *in_ptr = originalPixels.data();
    int *out_ptr = outputPixels.data();

    float c_real = 0;
    float c_imag = 0;
    float zoom = 0;
    int maxIter = 0;
    // fractal presets
    switch(fractalPreset)
    {
        case 1:
            // Disconnected Julia Set (basic swirling spiral)
            // controls the shape, position and detail level of the fractal
            c_real = -0.55f;
            c_imag =  0.52f;
            zoom   =  1.25f;
            maxIter  =  120;
            break;
        case 2:
            // Seahorse Spirals (S-curve double spirals)
            c_real = -0.74543f;
            c_imag =  0.11301f;
            zoom   =  1.20f;
            maxIter  =  180;
            break;
        case 3:
            // Lightning Dendrites (jagged branching cracks like shattered glass)
            c_real = -0.80f;
            c_imag =  0.156f;
            zoom   =  1.30f;
            maxIter  =  150;
            break;
        case 4:
            // San Marco Cathedral (gothic arches with repeating circular bulbs)
            c_real = -0.75f;
            c_imag =  0.00f;
            zoom   =  1.35f;
            maxIter  =  120;
            break;
        case 5:
            // Douady's Rabbit (three-lobed swirling clusters that repeat recursively)
            c_real = -0.123f;
            c_imag =  0.745f;
            zoom   =  1.25f;
            maxIter  =  120;
            break;
        case 6:
            // Siegel Disk Vortex (whirlpool nested inside asymmetric loops)
            c_real = -0.39054f;
            c_imag = -0.58679f;
            zoom   =  1.15f;
            maxIter  =  160;
            break;
        case 7:
            // Galaxy Pinwheel (spiral galaxy vortices)
            c_real = -0.77568f;
            c_imag =  0.13647f;
            zoom   =  1.20f;
            maxIter  =  220;
            break;
    }
    
    // keep the fractal proportional regardless of the image dimensions
    float aspect = (float)width / (float)height;

    float minDim;
    if (width < height)
    {
        minDim = (float)width;
    }
    else
    {
        minDim = (float)height;
    }

    // copy the image data to the accelerator and prepare the output buffer
    #pragma acc data copyin(in_ptr[0:totalElements]) copyout(out_ptr[0:totalElements])
    {
        // process all pixels in parallel since each pixel can be calculated independently
        #pragma acc parallel loop collapse(2)
        for (int py = 0; py < height; py++)
        {
            for (int px = 0; px < width; px++)
            {
                // convert pixel positions into coordinates centered around (0, 0)
                // zoom controls how much of the fractal is visible
                float zr0 = ((px - width  / 2.0f) / (0.5f * minDim)) * zoom;
                float zi0 = ((py - height / 2.0f) / (0.5f * minDim)) * zoom;

                float zr = zr0;
                float zi = zi0;

                // track the derivative, which is later used to estimate the distance to the fractal boundary
                float dzr = 1.0f;
                float dzi = 0.0f;

                float smoothIter = 0.0f;
                bool escaped = false;

                // save a couple of early iterations for additional image warping later
                float zr1 = zr0, zi1 = zi0;
                float zr2 = zr0, zi2 = zi0;

                // repeatedly apply the fractal formula z = z^2 + c to see whether the coordinate escapes
                for (int iter = 0; iter < maxIter; iter++)
                {
                    float dzr_next = 2.0f * (zr * dzr - zi * dzi);
                    float dzi_next = 2.0f * (zr * dzi + zi * dzr);
                    dzr = dzr_next;
                    dzi = dzi_next;

                    float zr_next = (zr * zr) - (zi * zi) + c_real;
                    float zi_next = (2.0f * zr * zi) + c_imag;

                    zr = zr_next;
                    zi = zi_next;

                    if (iter == 1)
                    {
                        zr1 = zr;
                        zi1 = zi;
                    }
                    if (iter == 2)
                    {
                        zr2 = zr;
                        zi2 = zi;
                    }

                    // if the magnitude gets too large, the coordinate is considered outside the fractal
                    float mag2 = zr * zr + zi * zi;
                    if (mag2 > 64.0f)
                    {
                        // smooth out the iteration count to avoid harsh transitions between colors
                        smoothIter = iter + 1.0f - log2f(log2f(mag2) * 0.5f);
                        escaped = true;
                        break;
                    }
                }

                // distance estimate & true fractal flow vectors (normal + spiral tangent)
                float distEst = 1.0f;
                float flowDirX = 0.0f;
                float flowDirY = 0.0f;
                float tangentX = 0.0f;
                float tangentY = 0.0f;

                if (escaped)
                {
                    // estimate how close the pixel is to the fractal boundary
                    float magZ  = sqrtf(zr * zr + zi * zi);
                    float magDZ = sqrtf(dzr * dzr + dzi * dzi) + 1e-12f;
                    distEst = 0.5f * magZ * logf(magZ) / magDZ;

                    // calculate normalized directions that follow the fractal contours
                    float zNormX = zr / (magZ + 1e-12f);
                    float zNormY = zi / (magZ + 1e-12f);
                    float dzNormX = dzr / magDZ;
                    float dzNormY = dzi / magDZ;

                    flowDirX = zNormX * dzNormX + zNormY * dzNormY;
                    flowDirY = zNormY * dzNormX - zNormX * dzNormY;

                    // rotate the flow direction to get a tangent that follows the spiral arms
                    tangentX = -flowDirY;
                    tangentY =  flowDirX;
                }

                // continuous fractal shape warping
                // blend the original coordinates with early fractal iterations to distort the image
                float sampleX = zr0 * 0.62f + zr1 * 0.28f + zr2 * 0.10f;
                float sampleY = zi0 * 0.62f + zi1 * 0.28f + zi2 * 0.10f;

                if (escaped)
                {
                    // combine two sine waves to create layered distortions along the fractal contours
                    float primaryWave   = sinf(smoothIter * 1.65f);
                    float secondaryWave = 0.45f * sinf(smoothIter * 3.30f);
                    float waveHeight    = primaryWave + secondaryWave;

                    // move the sampling position along the contour and spiral directions
                    float waveAmplitude = 0.135f;
                    float swirlPull     = 0.085f;
                    sampleX += flowDirX * waveHeight * waveAmplitude + tangentX * swirlPull;
                    sampleY += flowDirY * waveHeight * waveAmplitude + tangentY * swirlPull;

                    // add extra distortion near the fractal boundary to create tighter curls
                    if (distEst < 0.14f)
                    {
                        float edgePull = (0.14f - distEst) / 0.14f;
                        float curl = edgePull * edgePull;
                        sampleX += (flowDirX * 0.12f + tangentX * 0.10f) * curl;
                        sampleY += (flowDirY * 0.12f + tangentY * 0.10f) * curl;
                    }
                }

                // convert the warped coordinates into normalized image coordinates
                float u = (sampleX / (2.0f * 1.05f * aspect)) + 0.5f;
                float v = (sampleY / (2.0f * 1.05f)) + 0.5f;

                // mirror the coordinates when they move outside the image instead of leaving empty areas
                u = fabsf(fmodf(u + 6.0f, 2.0f));
                if (u > 1.0f)
                {
                    u = 2.0f - u;
                }

                v = fabsf(fmodf(v + 6.0f, 2.0f));
                if (v > 1.0f)
                {
                    v = 2.0f - v;
                }

                // bilinear lookup
                // find the four surrounding pixels and blend their colors for smoother image sampling
                float fx = u * (width - 1);
                float fy = v * (height - 1);

                int x0 = (int)fx;
                int y0 = (int)fy;

                int x1;
                if (x0 + 1 < width)
                {
                    x1 = x0 + 1;
                }
                else
                {
                    x1 = x0;
                }

                int y1;
                if (y0 + 1 < height)
                {
                    y1 = y0 + 1;
                }
                else
                {
                    y1 = y0;
                }

                float dx = fx - x0;
                float dy = fy - y0;

                // 00 = {0, 0}, 10 = {1, 0}, etc...
                int idx00 = (y0 * width + x0) * 3;
                int idx10 = (y0 * width + x1) * 3;
                int idx01 = (y1 * width + x0) * 3;
                int idx11 = (y1 * width + x1) * 3;

                float w00 = (1.0f - dx) * (1.0f - dy);
                float w10 = dx * (1.0f - dy);
                float w01 = (1.0f - dx) * dy;
                float w11 = dx * dy;

                float imgR = in_ptr[idx00]     * w00 + in_ptr[idx10]     * w10 + in_ptr[idx01]     * w01 + in_ptr[idx11]     * w11;
                float imgG = in_ptr[idx00 + 1] * w00 + in_ptr[idx10 + 1] * w10 + in_ptr[idx01 + 1] * w01 + in_ptr[idx11 + 1] * w11;
                float imgB = in_ptr[idx00 + 2] * w00 + in_ptr[idx10 + 2] * w10 + in_ptr[idx01 + 2] * w01 + in_ptr[idx11 + 2] * w11;

                // thin dark border along the fractal's internal fold seams
                // use the saved fractal values to generate narrow repeating crack-like lines
                float foldValue = (zr1 * zi1) + 0.5f * (zr2 - zi2);
                float crackDist = fabsf(fmodf(foldValue * 1.6f + 100.0f, 1.0f) - 0.5f);
                if (crackDist > 0.475f)
                {
                    imgR *= 0.35f;
                    imgG *= 0.42f;
                    imgB *= 0.52f;
                }

                // add some brightness variation along the fractal waves to give them a little more depth
                if (escaped)
                {
                    float waveShade = 1.0f + 0.16f * cosf(smoothIter * 1.65f);
                    imgR *= waveShade;
                    imgG *= waveShade;
                    imgB *= waveShade;
                }

                // radial factor: 1.0 at the dead center, fading smoothly toward 0.0 near the edges
                // used to make the color effect stronger around the center of the image
                float distFromCenter = sqrtf(zr0 * zr0 + zi0 * zi0);
                float centerWeight = 1.0f - (distFromCenter / 1.15f);
                if (centerWeight < 0.0f)
                {
                    centerWeight = 0.0f;
                }
                if (centerWeight > 1.0f)
                {
                    centerWeight = 1.0f;
                }

                float r = imgR;
                float g = imgG;
                float b = imgB;

                if (escaped)
                {
                    // generate a repeating color palette using cosine waves with different offsets for each RGB channel
                    float t = smoothIter * 0.055f;
                    float palR = 255.0f * (0.48f + 0.30f * cosf(6.28318f * (t + 0.00f)));
                    float palG = 255.0f * (0.48f + 0.30f * cosf(6.28318f * (t + 0.15f)));
                    float palB = 255.0f * (0.55f + 0.32f * cosf(6.28318f * (t + 0.35f)));

                    // create a bright rim near the fractal boundary
                    float rim = expf(-distEst * 75.0f);
                    if (rim > 1.0f)
                    {
                        rim = 1.0f;
                    }

                    // mix the fractal palette with the original image so the photo is still recognizable
                    float tintedR = imgR * 0.62f + (palR * 0.70f + 75.0f * rim) * 0.38f;
                    float tintedG = imgG * 0.62f + (palG * 0.75f + 95.0f * rim) * 0.38f;
                    float tintedB = imgB * 0.62f + (palB * 0.85f + 120.0f * rim) * 0.38f;

                    // darken a narrow area near the fractal boundary to give it a recessed appearance
                    float shadow = 1.0f;
                    if (distEst >= 0.016f && distEst < 0.032f)
                    {
                        float s = (0.032f - distEst) / 0.016f;
                        shadow = 1.0f - 0.28f * s;
                    }

                    // create two masks to control where the fractal color effect appears
                    // one is based on the iteration count and the other on the distance to the boundary
                    float iterMask = (smoothIter - 6.8f) / 2.2f;
                    if (iterMask < 0.0f)
                    {
                        iterMask = 0.0f;
                    }
                    if (iterMask > 1.0f)
                    {
                        iterMask = 1.0f;
                    }

                    float distMask = (0.018f - distEst) / 0.008f;
                    if (distMask < 0.0f)
                    {
                        distMask = 0.0f;
                    }
                    if (distMask > 1.0f)
                    {
                        distMask = 1.0f;
                    }

                    // use whichever mask is stronger to determine the final color effect
                    float fractalMask;
                    if (iterMask > distMask)
                    {
                        fractalMask = iterMask;
                    }
                    else
                    {
                        fractalMask = distMask;
                    }

                    // increase the color shift strength toward the center of the image
                    float shiftStrength = fractalMask * (0.9f + 2.0f * centerWeight);

                    // blend the original image with the fractal colors using the calculated strength
                    r = (imgR * shadow) * (1.0f - shiftStrength) + tintedR * shiftStrength;
                    g = (imgG * shadow) * (1.0f - shiftStrength) + tintedG * shiftStrength;
                    b = (imgB * shadow) * (1.0f - shiftStrength) + tintedB * shiftStrength;
                }

                // convert the final colors back to integers
                int outR = (int)r;
                int outG = (int)g;
                int outB = (int)b;

                // dlamp RGB to [0, 255]
                // keep all color values within the valid range for an 8-bit image
                if (outR < 0) 
                {
                    outR = 0; 
                }
                else if (outR > 255) 
                {
                    outR = 255;
                }
                if (outG < 0) 
                {
                    outG = 0; 
                } 
                else if (outG > 255) 
                {
                    outG = 255;
                }
                if (outB < 0) 
                {
                    outB = 0; 
                } 
                else if (outB > 255) 
                {
                    outB = 255;
                }

                // store the finished RGB values in the output image
                int outIdx = (py * width + px) * 3;
                out_ptr[outIdx]     = outR;
                out_ptr[outIdx + 1] = outG;
                out_ptr[outIdx + 2] = outB;
            }
        }
    }

    // replace the original image with the finished version
    originalPixels = outputPixels;
}

int main(int argc, char* argv[])
{
    string imageName;

    if(argc > 1)
        imageName = argv[1];
    else
        imageName = "samples/dsuPPM.ppm";

    ifstream inputImage(imageName);
    if(!inputImage)
    {
        cerr << "Could not find or open the file\n";
        return 1;
    }

    string buffer;
    inputImage >> buffer;
    if(buffer != "P3")
    {
        cerr << "Missing P3 header, or not an ASCII PPM\n";
        return 1;
    }

    int height;
    int width;
    int colorSize;
    inputImage >> width;
    inputImage >> height;
    inputImage >> colorSize;
    
    cout<< width  << "\n" << height << "\n" << colorSize << "\n";

    vector<int> originalPixels;
    int newPixel;
    while (inputImage >> newPixel)
    {
        originalPixels.push_back(newPixel);
    }
    inputImage.close();

    if(originalPixels.size() % 3 != 0 || originalPixels.size() != width * height * 3)
    {
        cerr << "Malformed or mismatched pixel sizes\n";
        return 1;
    }


    //ofstream image("blurTest.ppm");
    ofstream image("output.ppm");

    image << "P3\n" << width << " " << height << "\n255\n";

    int input = 1;
    int strengthInput, smoothInput, numBlurs, fractalPreset;
    vector<int> commands;
    queue<int> args;

    while(input > 0 && input < 9)
    {
        cout << "What would you like to do to the image? \n";
        cout << "1. Blur Method 1\n";
        cout << "2. Blur Method 2 \n";
        cout << "3. Invert \n";
        cout << "4. Grayscale \n";
        cout << "5. Sepia \n";
        cout << "6. Noise \n";
        cout << "7. Pixel Max \n";
        cout << "8. Fractal Compression \n";
        cout << "Press anything else to begin edits. \n";
        cin >> input;
        commands.push_back(input);

        switch(input)
        {
            case 1:
                smoothInput = 0;
                cout << "Would you like a smooth blur? (1 for yes, 0 for no) \n";
                cin >> smoothInput;
                args.push(smoothInput);

                strengthInput = 0;
                cout << "What strength would you like the blur to be? (1-100) \n";
                cin >> strengthInput;
                args.push(strengthInput);
                
                break;
            case 2:
                numBlurs = 0;
                cout << "How many times would you like to blur the image? (1-100) \n";
                cin >> numBlurs;
                args.push(numBlurs);

                break;
            case 6:
                strengthInput = 0;
                cout << "What strength would you like the noise to be? (1-200) \n";
                cin >> strengthInput;
                args.push(strengthInput);

                break;
            case 8:
                fractalPreset = 0;
                cout << "Which fractal would you like to compress the image into? (1-7) \n";
                cout << "   1. Disconnected Julia Set (basic swirling spiral)\n";
                cout << "   2. Seahorse Spirals (S-curve double spirals)\n";
                cout << "   3. Lightning Dendrites (jagged branching cracks like shattered glass)\n";
                cout << "   4. San Marco Cathedral (gothic arches with repeating circular bulbs)\n";
                cout << "   5. Douady's Rabbit (three-lobed swirling clusters that repeat recursively)\n";
                cout << "   6. Siegel Disk Vortex (whirlpool nested inside asymmetric loops)\n";
                cout << "   7. Galaxy Pinwheel (spiral galaxy vortices)\n";
                cin >> fractalPreset;
                args.push(fractalPreset);
     
                break;
        }
    }

    cout << "Starting edits..." << endl;
    auto start = chrono::steady_clock::now();
    
    for(int i = 0; i < commands.size(); i++)
    {
        if(commands[i] == 1)
        {
            int smoothInput = args.front();
            args.pop();

            int strengthInput = args.front();
            args.pop();

            blur(originalPixels, height, width, smoothInput, strengthInput);
        }
        else if(commands[i] == 2)
        {
            int numBlurs = args.front();
            args.pop();

            for(int j = 0; j < numBlurs; j++)
            {
                blur2(originalPixels, width);
            }
        }
        else if(commands[i] == 3)
        {
            invert(originalPixels);
        }
        else if(commands[i] == 4)
        {
            grayscale(originalPixels);
        }
        else if(commands[i] == 5)
        {
            sepia(originalPixels);
        }
        else if(commands[i] == 6)
        {
            int strengthInput = args.front();
            args.pop();

            noise(originalPixels, strengthInput);
        }
        else if(commands[i] == 7)
        {
            pixelMax(originalPixels);
        }
        else if(commands[i] == 8)
        {
            int fractalPreset = args.front();
            args.pop();
            
            fractal(originalPixels, width, height, fractalPreset);
        }
    }

    auto end = chrono::steady_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    cout << "Edits took: " << duration.count() << " milliseconds or " << std::chrono::duration_cast<std::chrono::seconds>(duration).count() << " seconds." << endl;

    // Write originalPixels to the output file
    for(int i = 0; i < originalPixels.size(); i += 3)
    {
        image << originalPixels[i] << " " << originalPixels[i + 1] << " " << originalPixels[i + 2] << "\n";
    }

    image.close();

    cout << "File closed." << endl;
}
