/* Minimal STREAM triad. Multi-threaded, big enough to defeat the 64MB L3. */
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#define N (200L*1000L*1000L)   /* 200M doubles x 8B x 3 arrays = 4.8GB */
int main(void){
    double *a=malloc(N*8), *b=malloc(N*8), *c=malloc(N*8);
    if(!a||!b||!c){puts("alloc failed");return 1;}
    #pragma omp parallel for
    for(long i=0;i<N;i++){a[i]=1.0;b[i]=2.0;c[i]=0.0;}
    double best=0;
    for(int r=0;r<5;r++){
        double t=omp_get_wtime();
        #pragma omp parallel for
        for(long i=0;i<N;i++) c[i]=a[i]+3.0*b[i];
        t=omp_get_wtime()-t;
        double gbs=(3.0*N*8.0)/t/1e9;   /* 2 reads + 1 write */
        if(gbs>best)best=gbs;
    }
    printf("threads=%d  STREAM triad best: %.1f GB/s\n", omp_get_max_threads(), best);
    return 0;
}
