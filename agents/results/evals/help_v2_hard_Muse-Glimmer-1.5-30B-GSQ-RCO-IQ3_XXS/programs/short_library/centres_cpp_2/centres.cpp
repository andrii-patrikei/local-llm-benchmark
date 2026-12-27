#include <complex>
#include <vector>
#include <algorithm>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <cmath>
#include <omp.h>
using cd = std::complex<double>;
using cld = std::complex<long double>;
struct Aff { double a0,a1,a2,r; };
static Aff addAff(const Aff&a,const Aff&b){ return {a.a0+b.a0,a.a1+b.a1,a.a2+b.a2,a.r+b.r}; }
static Aff subAff(const Aff&a,const Aff&b){ return {a.a0-b.a0,a.a1-b.a1,a.a2-b.a2,a.r+b.r}; }
static Aff mulAff(const Aff&a,const Aff&b){
    double c0=a.a0*b.a0, c1=a.a0*b.a1+b.a0*a.a1, c2=a.a0*b.a2+b.a0*a.a2;
    double r=std::abs(a.a1*b.a1)+std::abs(a.a1*b.a2)+std::abs(a.a2*b.a1)+std::abs(a.a2*b.a2)
        +std::abs(a.a1)*b.r+std::abs(a.a2)*b.r+std::abs(b.a1)*a.r+std::abs(b.a2)*a.r+a.r*b.r
        +std::abs(a.a0)*b.r+std::abs(b.a0)*a.r;
    return {c0,c1,c2,r};
}
static Aff halfAff(const Aff&a){ return {a.a0/2,a.a1/2,a.a2/2,a.r/2}; }
struct CplxAff { Aff x,y; };
static CplxAff squareAff(const CplxAff&z){
    CplxAff s;
    s.x = subAff(mulAff(z.x,z.x), mulAff(z.y,z.y));
    Aff p = addAff(z.x,z.y), q = subAff(z.x,z.y);
    s.y = halfAff(subAff(mulAff(p,p), mulAff(q,q)));
    return s;
}
static bool containsZeroAff(const Aff&a){
    double lo=a.a0-std::abs(a.a1)-std::abs(a.a2)-a.r;
    double hi=a.a0+std::abs(a.a1)+std::abs(a.a2)+a.r;
    return lo<=0 && 0<=hi;
}
struct Rect { double x0,x1,y0,y1; };
static Rect squareRect(const Rect &r) {
    auto sqrange = [](double a,double b)->std::pair<double,double>{
        double lo = (a<=0 && 0<=b) ? 0.0 : std::min(a*a,b*b);
        double hi = std::max(a*a,b*b);
        return {lo,hi};
    };
    auto xr = sqrange(r.x0,r.x1), yr = sqrange(r.y0,r.y1);
    Rect out;
    out.x0 = xr.first - yr.second;
    out.x1 = xr.second - yr.first;
    double vals[4] = {2*r.x0*r.y0, 2*r.x0*r.y1, 2*r.x1*r.y0, 2*r.x1*r.y1};
    out.y0 = *std::min_element(vals, vals+4);
    out.y1 = *std::max_element(vals, vals+4);
    return out;
}
static bool escapesAll(const Rect &box){
    Rect z{0,0,0,0};
    for(int k=1;k<=12;++k){
        Rect s=squareRect(z);
        z.x0=s.x0+box.x0; z.x1=s.x1+box.x1; z.y0=s.y0+box.y0; z.y1=s.y1+box.y1;
        double cx = (z.x0<=0 && 0<=z.x1) ? 0.0 : std::min(std::abs(z.x0),std::abs(z.x1));
        double cy = (z.y0<=0 && 0<=z.y1) ? 0.0 : std::min(std::abs(z.y0),std::abs(z.y1));
        if (cx*cx+cy*cy > 4.0) return true; // all points escape
    }
    return false;
}
static int possibleAff(double x0,double x1,double y0,double y1){
    if (escapesAll({x0,x1,y0,y1})) return 0;
    double hx=(x1-x0)/2, hy=(y1-y0)/2;
    CplxAff c{{(x0+x1)/2,hx,0,0},{(y0+y1)/2,0,hy,0}};
    CplxAff z{{0,0,0,0},{0,0,0,0}};
    for(int k=1;k<=12;++k){
        CplxAff s=squareAff(z);
        z.x=addAff(s.x,c.x); z.y=addAff(s.y,c.y);
        if(!std::isfinite(z.x.a0)||!std::isfinite(z.y.a0)||std::abs(z.x.a0)>1e6||std::abs(z.y.a0)>1e6) return -1;
    }
    return (containsZeroAff(z.x)&&containsZeroAff(z.y))?1:0;
}
static bool newtonLD(cld c, cld &out){
    for(int it=0;it<60;++it){
        cld z=0.0L,d=0.0L;
        for(int k=1;k<=12;++k){ d=2.0L*z*d+1.0L; z=z*z+c; }
        if(std::abs(d)<1e-18L) return false;
        cld step=z/d;
        if(std::abs(step)<1e-18L){ out=c-step; return true; }
        c-=step;
        if(std::abs(c)>10.0L) return false;
    }
    return false;
}
static bool verify(cld c){
    cld z=0.0L;
    for(int k=1;k<=12;++k){ z=z*z+c; if(k<12 && std::abs(z)<1e-10L) return false; }
    return std::abs(z)<1e-12L;
}
struct Box{ double x0,x1,y0,y1; };

void process(Box b, std::vector<cld>&res){
    if(possibleAff(b.x0,b.x1,b.y0,b.y1)==0) return;
    double w=b.x1-b.x0;
    if(w<=1e-7){
        bool any=false;
        for(double fx:{0.2,0.4,0.6,0.8}) for(double fy:{0.2,0.4,0.6,0.8}){
            cld s(b.x0+fx*w, b.y0+fy*(b.y1-b.y0));
            cld out;
            if(newtonLD(s,out)&&verify(out)){
                bool dup=false;
                for(auto &e: res) if(std::abs(e-out)<1e-9L) dup=true;
                if(!dup){ res.push_back(out); any=true; }
            }
        }
        return;
    }
    double xm=(b.x0+b.x1)/2, ym=(b.y0+b.y1)/2;
    process({b.x0,xm,b.y0,ym},res); process({xm,b.x1,b.y0,ym},res);
    process({b.x0,xm,ym,b.y1},res); process({xm,b.x1,ym,b.y1},res);
}
int main(){
    std::vector<Box> top;
    for(int i=0;i<4;++i) for(int j=0;j<4;++j)
        top.push_back({-2.1+i*1.05,-2.1+(i+1)*1.05,-1.7+j*0.85,-1.7+(j+1)*0.85});
    std::vector<cld> all;
    #pragma omp parallel
    {
        std::vector<cld> local;
        #pragma omp for schedule(dynamic)
        for(size_t i=0;i<top.size();++i) process(top[i],local);
        #pragma omp critical
        all.insert(all.end(),local.begin(),local.end());
    }
    std::cout<<"raw="<<all.size()<<"\n";
    std::sort(all.begin(),all.end(),[](const cld&a,const cld&b){
        if(std::abs(a.real()-b.real())>1e-12L) return a.real()<b.real();
        return a.imag()<b.imag();
    });
    std::vector<cld> uniq;
    for(auto &c:all){ if(!uniq.empty() && std::abs(c-uniq.back())<1e-9L) continue; uniq.push_back(c); }
    int realCount=0; long double minDist=1e30L;
    for(size_t i=0;i<uniq.size();++i){
        if(std::abs(uniq[i].imag())<1e-11L) ++realCount;
        for(size_t j=i+1;j<uniq.size();++j) minDist=std::min(minDist,std::abs(uniq[i]-uniq[j]));
    }
    std::cout<<"uniq="<<uniq.size()<<" real="<<realCount<<" minDist="<<(double)minDist<<"\n";
    std::ofstream out("centres.csv"); out<<"x,y\n"; out<<std::fixed<<std::setprecision(17);
    for(auto &c:uniq){ double y=std::abs(c.imag())<1e-11L?0.0:(double)c.imag(); out<<(double)c.real()<<","<<y<<"\n"; }
    std::ofstream j("results.json"); j<<"{\"centres\": "<<uniq.size()<<", \"real\": "<<realCount<<"}\n";
    return 0;
}
