#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

extern "C" void signed_mm(const double* points, size_t n, const double* edges,
                          size_t m, double* out) {
    for (size_t i=0; i<n; ++i) {
        double x=points[2*i], y=points[2*i+1];
        double best=std::numeric_limits<double>::infinity();
        bool inside=false;
        for(size_t j=0; j<m; ++j) {
            const double* e=edges+4*j;
            const double dx=e[2]-e[0], dy=e[3]-e[1];
            if ((e[1]>y)!=(e[3]>y) && x<e[0]+(y-e[1])*dx/dy) inside=!inside;
            const double gx=std::max(0.,std::max(std::min(e[0],e[2])-x,x-std::max(e[0],e[2])));
            if(gx*gx>best) continue;
            const double gy=std::max(0.,std::max(std::min(e[1],e[3])-y,y-std::max(e[1],e[3])));
            if(gx*gx+gy*gy>best) continue;
            const double u=x-e[0], v=y-e[1], den=dx*dx+dy*dy;
            const double t=den?std::clamp((u*dx+v*dy)/den,0.,1.):0.;
            const double a=u-t*dx, b=v-t*dy;
            best=std::min(best,a*a+b*b);
        }
        out[i]=(inside?-1.:1.)*std::sqrt(best);
    }
}
