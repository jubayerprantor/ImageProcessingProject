#include <vector>
#include <iostream>
#include <fstream>
using namespace std;

int main()
{
    int height = 256;
    int width = 256;
    ofstream image("Gradient.ppm");

    vector<int> grid;

    image << "P3\n" << height << " " << width << "\n255\n";

    for(int h = 0; h < height; h++)
    {
        for(int w = 0; w < width; w++)
        {
            int r = h + w * 2;
            int g = (w + 1) / (h + 1);
            int b = w + (h / 2);

            if(r > 255) r = 255;
            if(r < 0) r = 0;

            if(g > 255) g = 255;
            if(g < 0) g = 0;

            if(b > 255) b = 255;
            if(b < 0) b = 0;

            grid.push_back(r);
            grid.push_back(g);
            grid.push_back(b);
        }
    }
    for(int i = 0; i < grid.size(); i += 3)
    {
        image << grid[i] << " " << grid[i + 1] << " " << grid[i + 2] << "\n";
    }

    image.close();


}