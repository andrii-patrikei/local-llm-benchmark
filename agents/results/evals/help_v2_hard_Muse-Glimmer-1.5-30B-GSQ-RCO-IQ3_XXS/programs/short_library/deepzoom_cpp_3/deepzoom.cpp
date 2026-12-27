#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <sstream>
#include <vector>
constexpr int LIMBS = 6;
constexpr int FRAC = 320;
struct Mag { uint64_t v[LIMBS]{}; };
struct Num { int sign = 0; Mag mag{}; };
static bool mag_zero(const Mag& m){ for(int i=0;i<LIMBS;i++) if(m.v[i]) return false; return true; }
static int mag_cmp(const Mag& a,const Mag& b){ for(int i=LIMBS-1;i>=0;--i) if(a.v[i]!=b.v[i]) return a.v[i]>b.v[i]?1:-1; return 0; }
static Mag mag_add(const Mag& a,const Mag& b){ Mag r; unsigned __int128 carry=0; for(int i=0;i<LIMBS;i++){ unsigned __int128 s=(unsigned __int128)a.v[i]+b.v[i]+carry; r.v[i]=(uint64_t)s; carry=s>>64; } return r; }
static Mag mag_sub(const Mag& a,const Mag& b){ Mag r; uint64_t borrow=0; for(int i=0;i<LIMBS;i++){ unsigned __int128 av=a.v[i], bv=(unsigned __int128)b.v[i]+borrow; if(av>=bv){ r.v[i]=(uint64_t)(av-bv); borrow=0; } else { r.v[i]=(uint64_t)(av+((unsigned __int128)1<<64)-bv); borrow=1; } } return r; }
static Num make_num(int sign,const Mag& m){ Num n; if(mag_zero(m)){ n.sign=0; } else { n.sign=sign; n.mag=m; } return n; }
static Num add_signed(const Num& a,const Num& b){
 if(a.sign==0) return b;
 if(b.sign==0) return a;
 if(a.sign==b.sign) return make_num(a.sign, mag_add(a.mag,b.mag));
 int c=mag_cmp(a.mag,b.mag);
 if(c==0){ Num z; return z; }
 if(c>0) return make_num(a.sign, mag_sub(a.mag,b.mag));
 return make_num(b.sign, mag_sub(b.mag,a.mag));
}
static Num neg_num(const Num& a){ Num r=a; r.sign=-a.sign; return r; }
static Mag mul_shift(const Mag& a,const Mag& b){
 unsigned __int128 prod[2*LIMBS]={};
 for(int i=0;i<LIMBS;i++) for(int j=0;j<LIMBS;j++){
   unsigned __int128 cur=prod[i+j]+(unsigned __int128)a.v[i]*b.v[j];
   prod[i+j]=(uint64_t)cur; unsigned __int128 carry=cur>>64;
   int k=i+j+1; while(carry && k<2*LIMBS){ unsigned __int128 s=(unsigned __int128)prod[k]+carry; prod[k]=(uint64_t)s; carry=s>>64; k++; }
 }
 Mag r; int shift=FRAC/64;
 for(int i=0;i<LIMBS;i++) r.v[i]=(uint64_t)prod[i+shift];
 return r;
}
static Num mul_signed(const Num& a,const Num& b){
 if(a.sign==0||b.sign==0){ Num z; return z; }
 return make_num(a.sign*b.sign, mul_shift(a.mag,b.mag));
}
static Mag double_mag(const Mag& a){ Mag r; unsigned __int128 carry=0; for(int i=0;i<LIMBS;i++){ unsigned __int128 s=(unsigned __int128)a.v[i]*2+carry; r.v[i]=(uint64_t)s; carry=s>>64; } return r; }
static bool escaped(const Num& a,const Num& b){
 unsigned __int128 p1[2*LIMBS+2]={}, p2[2*LIMBS+2]={};
 auto square=[&](const Mag& m, unsigned __int128* out){
   for(int i=0;i<LIMBS;i++) for(int j=0;j<LIMBS;j++){
     unsigned __int128 cur=out[i+j]+(unsigned __int128)m.v[i]*m.v[j];
     out[i+j]=(uint64_t)cur; unsigned __int128 carry=cur>>64; int k=i+j+1;
     while(carry && k<2*LIMBS){ unsigned __int128 s=(unsigned __int128)out[k]+carry; out[k]=(uint64_t)s; carry=s>>64; k++; }
   } };
 square(a.mag,p1); square(b.mag,p2);
 unsigned __int128 sum[2*LIMBS+2]={};
 for(int i=0;i<2*LIMBS;i++){ unsigned __int128 s=(unsigned __int128)p1[i]+p2[i]+(sum[i]>>0); sum[i]=(uint64_t)s; /* carry handled below */ }
 // redo sum with carry properly
 for(int i=0;i<2*LIMBS+2;i++) sum[i]=0;
 unsigned __int128 carry=0;
 for(int i=0;i<2*LIMBS+2;i++){ unsigned __int128 s=(unsigned __int128)p1[i]+p2[i]+carry; sum[i]=(uint64_t)s; carry=s>>64; }
 int p=2*FRAC+2; int limb=p/64; uint64_t thr=(uint64_t)1<<(p%64);
 for(int i=2*LIMBS+1;i>limb;--i) if(sum[i]) return true;
 if(sum[limb]>thr) return true;
 if(sum[limb]==thr){ for(int i=limb-1;i>=0;--i) if(sum[i]) return true; }
 return false;
}
// Parse decimal string (exact) into scaled fixed point (value * 2^FRAC), rounding to nearest.
static Num parse_scaled(const std::string& s){
 int sign=1; std::string t=s;
 if(!t.empty() && t[0]=='-'){ sign=-1; t=t.substr(1); }
 else if(!t.empty() && t[0]=='+'){ t=t.substr(1); }
 int dot=(int)t.find('.');
 std::string digits;
 if(dot==(int)std::string::npos){ digits=t; } else { digits=t.substr(0,dot)+t.substr(dot+1); }
 int frac_digits = (dot==(int)std::string::npos)?0:(int)t.size()-dot-1;
 // big integer digits, little endian uint64 limbs (enough: 61 digits < 2^204)
 std::vector<unsigned __int128> dummy;
 std::vector<uint64_t> big(16,0);
 for(char ch: digits){ if(ch<'0'||ch>'9') continue; unsigned __int128 carry=ch-'0'; for(size_t i=0;i<big.size();i++){ unsigned __int128 v=(unsigned __int128)big[i]*10+carry; big[i]=(uint64_t)v; carry=v>>64; } }
 // shift left FRAC bits: insert FRAC/64 zero limbs
 int shift=FRAC/64;
 std::vector<uint64_t> shifted(big.size()+shift,0);
 for(size_t i=0;i<big.size();i++) shifted[i+shift]=big[i];
 // divide by 10^frac_digits, rounding at last division
 for(int k=0;k<frac_digits;k++){
   unsigned __int128 rem=0;
   for(int i=(int)shifted.size()-1;i>=0;--i){ unsigned __int128 cur=rem* ((unsigned __int128)1<<64) + shifted[i]; shifted[i]=(uint64_t)(cur/10); rem=cur%10; }
   if(k==frac_digits-1 && rem>=5){
     int i=0; unsigned __int128 carry=1; while(i<(int)shifted.size() && carry){ unsigned __int128 v=(unsigned __int128)shifted[i]+carry; shifted[i]=(uint64_t)v; carry=v>>64; i++; }
   }
 }
 Mag m; for(int i=0;i<LIMBS;i++) m.v[i]=(i<(int)shifted.size())?shifted[i]:0;
 return make_num(sign,m);
}
static Num mul_small(const Num& a,int k){
 if(k==0||a.sign==0){ Num z; return z; }
 int ak=k<0?-k:k; Mag r; unsigned __int128 carry=0; for(int i=0;i<LIMBS;i++){ unsigned __int128 v=(unsigned __int128)a.mag.v[i]*(uint64_t)ak+carry; r.v[i]=(uint64_t)v; carry=v>>64; } return make_num(a.sign*(k<0?-1:1),r);
}
int main(){
 std::ifstream in("centre.txt");
 std::string line; std::string xs, ys;
 while(std::getline(in,line)){ std::istringstream ss(line); std::string tag,val; if(!(ss>>tag>>val)) continue; if(tag=="x") xs=val; else if(tag=="y") ys=val; }
 if(xs.empty()||ys.empty()) return 1;
 Num cx0=parse_scaled(xs); Num cy0=parse_scaled(ys);
 Num step;
 std::string ss="0."; for(int i=0;i<51;i++) ss+='0'; ss+='3';
 step=parse_scaled(ss);
 constexpr int COLS=240, ROWS=160, MAXN=5000;
 std::vector<uint16_t> counts((size_t)ROWS*COLS,0);
 #pragma omp parallel for schedule(static)
 for(int i=0;i<ROWS;i++){
   for(int j=0;j<COLS;j++){
     Num cx=add_signed(cx0, mul_small(step, j-120));
     Num cy=add_signed(cy0, mul_small(step, 80-i));
     Num a{0,Mag{}}, b{0,Mag{}};
     uint16_t cnt=0;
     for(int n=1;n<=MAXN;n++){
       Num a2=mul_signed(a,a);
       Num b2=mul_signed(b,b);
       Num na=add_signed(add_signed(a2,neg_num(b2)),cx);
       Num ab=mul_signed(a,b);
       Num nb=add_signed(make_num(ab.sign,double_mag(ab.mag)),cy);
       a=na; b=nb;
       if(escaped(a,b)){ cnt=(uint16_t)n; break; }
     }
     counts[(size_t)i*COLS+j]=cnt;
   }
 }
 {
   std::ofstream out("counts.bin",std::ios::binary);
   for(uint16_t c: counts){ uint8_t lo=(uint8_t)(c&0xff); uint8_t hi=(uint8_t)(c>>8); out.put((char)lo); out.put((char)hi); }
 }
 uint64_t inside=0,total=0; uint32_t smallest=0;
 for(uint16_t c: counts){ if(c==0) inside++; else { total+=c; if(smallest==0||c<smallest) smallest=c; } }
 std::ofstream js("results.json");
 js<<"{\"inside\": "<<inside<<", \"smallest\": "<<smallest<<", \"total\": "<<total<<"}\n";
 return 0;
}
