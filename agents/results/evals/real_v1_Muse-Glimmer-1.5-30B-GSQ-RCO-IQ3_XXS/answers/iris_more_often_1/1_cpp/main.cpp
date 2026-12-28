#include <bits/stdc++.h>
using namespace std;

struct RNG {
    long long x;
    RNG(long long seed=0): x(seed) {}
    double next() {
        x = (1103515245LL * x + 12345) % 2147483648LL; // 2^31
        return (double)x / 2147483648.0;
    }
};

struct Flower {
    double v[4];
    string species;
    int spIdx; //0 setosa,1 versicolor,2 virginica
};

int main(){
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    vector<Flower> raw;
    ifstream in("iris.csv");
    string line;
    if(!getline(in,line)) return 1;
    while(getline(in,line)){
        if(line.empty()) continue;
        // parse 4 numbers and species quoted
        vector<string> parts;
        string cur;
        for(char c: line){
            if(c==','){ parts.push_back(cur); cur.clear(); }
            else cur.push_back(c);
        }
        parts.push_back(cur);
        if(parts.size()!=5) continue;
        Flower f;
        for(int k=0;k<4;k++) f.v[k]=stod(parts[k]);
        string sp=parts[4];
        // strip quotes
        string s;
        for(char c: sp) if(c!='"') s.push_back(c);
        f.species=s;
        if(s=="setosa") f.spIdx=0;
        else if(s=="versicolor") f.spIdx=1;
        else if(s=="virginica") f.spIdx=2;
        else f.spIdx=-1;
        raw.push_back(f);
    }
    int N=raw.size();
    // scale
    double mean[4]={0,0,0,0};
    for(auto &f: raw) for(int k=0;k<4;k++) mean[k]+=f.v[k]/N;
    double var[4]={0,0,0,0};
    for(auto &f: raw) for(int k=0;k<4;k++){ double d=f.v[k]-mean[k]; var[k]+=d*d/(N-1); }
    double sd[4]; for(int k=0;k<4;k++) sd[k]=sqrt(var[k]);
    vector<Flower> data=raw;
    double low[4], high[4];
    for(int k=0;k<4;k++){ low[k]=1e100; high[k]=-1e100; }
    for(auto &f: data){
        for(int k=0;k<4;k++){
            f.v[k]=(f.v[k]-mean[k])/sd[k];
            low[k]=min(low[k], f.v[k]);
            high[k]=max(high[k], f.v[k]);
        }
    }

    vector<int> listA;
    for(int i=0;i<N;i++) listA.push_back(i);
    vector<int> listB=listA;
    for(int rep=0; rep<3; rep++){
        for(int i=0;i<N;i++) if(data[i].spIdx==0) listB.push_back(i);
    }

    long long setosa_a=0, setosa_b=0, others_a=0, others_b=0;
    double qe_sum_a=0, qe_sum_b=0;
    int maps_with_more=0;

    auto run_map = [&](int seed, const vector<int>& lst,
                       long long &setosaCnt, long long &othersCnt, double &qe)->void {
        RNG rng(seed);
        const int R=8, C=5, NN=40;
        double w[40][4];
        for(int node=0; node<NN; node++){
            for(int k=0;k<4;k++){
                double u=rng.next();
                w[node][k]= low[k] + u*(high[k]-low[k]);
            }
        }
        for(int t=0; t<10000; t++){
            double u=rng.next();
            int idx = (int)(u * (double)lst.size()); // floor, u<1
            if(idx>= (int)lst.size()) idx=lst.size()-1;
            int fi = lst[idx];
            // winner
            int best=-1; double bestd=1e100;
            for(int node=0; node<NN; node++){
                double d2=0;
                for(int k=0;k<4;k++){ double d=data[fi].v[k]-w[node][k]; d2+=d*d; }
                double d=sqrt(d2);
                if(d < bestd - 1e-15){ // strict; tie smaller node kept because iterate increasing and only replace if strictly less
                    // Actually need exact tie handling: if d==bestd keep earlier. Using epsilon would break near ties incorrectly.
                    // Re-evaluate below: we will use plain < without epsilon in final? Let's use plain comparison.
                }
            }
            // redo winner with plain <
            best=-1; bestd=1e100;
            for(int node=0; node<NN; node++){
                double d2=0;
                for(int k=0;k<4;k++){ double d=data[fi].v[k]-w[node][k]; d2+=d*d; }
                if(d2 < bestd){ bestd=d2; best=node; }
            }
            double a = 0.5 - 0.49 * (double)t / 9999.0;
            double s = 3.0 - 2.5 * (double)t / 9999.0;
            int br = best / C, bc = best % C;
            for(int node=0; node<NN; node++){
                int r=node/C, c=node%C;
                double dr=(double)r-br, dc=(double)c-bc;
                double dgrid=sqrt(dr*dr+dc*dc);
                double h=exp(-dgrid*dgrid/(2.0*s*s));
                double factor=a*h;
                for(int k=0;k<4;k++){
                    w[node][k] += factor * (data[fi].v[k] - w[node][k]);
                }
            }
        }
        // assignment
        int cnt[40][3]={};
        double qsum=0.0;
        for(int fi=0; fi<N; fi++){
            int best=-1; double bestd2=1e100; double bestd=0;
            for(int node=0; node<NN; node++){
                double d2=0;
                for(int k=0;k<4;k++){ double d=data[fi].v[k]-w[node][k]; d2+=d*d; }
                if(d2 < bestd2){ bestd2=d2; best=node; }
            }
            bestd=sqrt(bestd2);
            qsum+=bestd;
            cnt[best][data[fi].spIdx]++;
        }
        qe = qsum / N;
        setosaCnt=0; othersCnt=0;
        for(int node=0; node<NN; node++){
            int mx = max({cnt[node][0], cnt[node][1], cnt[node][2]});
            if(mx==0) continue;
            int winners=0; int winIdx=-1;
            for(int sp=0; sp<3; sp++) if(cnt[node][sp]==mx){ winners++; winIdx=sp; }
            if(winners!=1) continue;
            if(winIdx==0) setosaCnt++;
            else othersCnt++;
        }
    };

    for(int seed=1; seed<=20; seed++){
        long long sa, oa, sb, ob; double qa, qb;
        run_map(seed, listA, sa, oa, qa);
        run_map(seed, listB, sb, ob, qb);
        setosa_a+=sa; others_a+=oa; setosa_b+=sb; others_b+=ob;
        qe_sum_a+=qa; qe_sum_b+=qb;
        if(sb>sa) maps_with_more++;
        cerr<<"seed "<<seed<<" A setosa="<<sa<<" others="<<oa<<" qe="<<qa
            <<" B setosa="<<sb<<" others="<<ob<<" qe="<<qb<<"\n";
    }
    double qe_a = qe_sum_a/20.0;
    double qe_b = qe_sum_b/20.0;
    ofstream out("results.json");
    out<<std::setprecision(17)<<std::fixed;
    // integers should not be fixed decimal; handle separately
    out.unsetf(ios::fixed);
    out<<"{\n";
    out<<"  \"setosa_nodes_a\": "<<setosa_a<<",\n";
    out<<"  \"setosa_nodes_b\": "<<setosa_b<<",\n";
    out<<"  \"others_nodes_a\": "<<others_a<<",\n";
    out<<"  \"others_nodes_b\": "<<others_b<<",\n";
    out<<std::setprecision(17);
    out<<"  \"quantization_error_a\": "<<qe_a<<",\n";
    out<<"  \"quantization_error_b\": "<<qe_b<<",\n";
    out.unsetf(ios::floatfield);
    out<<"  \"maps_with_more\": "<<maps_with_more<<"\n";
    out<<"}\n";
    return 0;
}
