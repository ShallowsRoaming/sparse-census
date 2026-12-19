#include <cstdint>
#include <limits>
#include <vector>
#include <algorithm>

extern "C" __declspec(dllexport) void packed_census_wta(
    const uint64_t* left, const uint64_t* right, const uint64_t* masks,
    int h, int w, int16_t* prediction) {
    const int area = h*w;
    const int stride = w+1;
    std::vector<int> integral((h+1)*stride, 0);
    std::vector<int> best(area, std::numeric_limits<int>::max());
    std::fill(prediction, prediction+area, int16_t(-1));
    for (int d=0; d<std::min(256,w-14); ++d) {
        // Only boxes with complete 7-pixel support are compared below.
        for (int y=3; y<h-3; ++y) {
            int sum=0;
            const int row=y*w;
            int* dest=&integral[(y+1)*stride];
            dest[d+3]=0;
            const int* previous=&integral[y*stride];
            for (int x=d+3; x<w-3; ++x) {
                const int a=row+x;
                const int b=a-d;
                sum += __builtin_popcountll((left[a]^right[b])&masks[0]);
                sum += __builtin_popcountll((left[area+a]^right[area+b])&masks[1]);
                sum += __builtin_popcountll((left[2*area+a]^right[2*area+b])&masks[2]);
                dest[x+1]=previous[x+1]+sum;
            }
        }
        for (int y=7; y<h-7; ++y) {
            const int* top=&integral[(y-4)*stride];
            const int* bottom=&integral[(y+5)*stride];
            for (int x=d+7; x<w-7; ++x) {
                const int score=bottom[x+5]-bottom[x-4]-top[x+5]+top[x-4];
                const int index=y*w+x;
                if(score<best[index]) {
                    best[index]=score;
                    prediction[index]=static_cast<int16_t>(d);
                }
            }
        }
    }
}

