#include <bits/stdc++.h>
using namespace std;

struct RNG {
    long long x;
    RNG(long long seed=1): x(seed) {}
    double next() {
        x = (1103515245LL * x + 12345) % 2147483648LL;
        return (double)x / 2147483648.0;
    }
};

int main(){
    // parse iris.csv
    ifstream in("iris.csv");
    string line;
    vector<array<double,4>> raw;
    vector<string> species_raw;
    bool first=true;
    while (std::getline(in, line)) {
        if(line.empty()) continue;
        if(first){ first=false; continue; }
        // split by comma
        vector<string> parts;
        string cur;
        for(char c: line){
            if(c==','){ parts.push_back(cur); cur.clear(); }
            else cur.push_back(c);
        }
        parts.push_back(cur);
        if(parts.size()!=5) continue;
        array<double,4> v;
        for(int k=0;k<4;k++) v[k]=stod(parts[k]);
        raw.push_back(v);
        string sp=parts[4];
        // strip quotes
        sp.erase(remove(sp.begin(), sp.end(), '"'), sp.end());
        species_raw.push_back(sp);
    }
    int N=raw.size();
    // scaling n-1
    vector<double> mean(4,0), sd(4,0), low(4), high(4);
    for(int k=0;k<4;k++){
        double m=0; for(auto &r: raw) m+=r[k]; m/=N; mean[k]=m;
        double var=0; for(auto &r: raw) var+=(r[k]-m)*(r[k]-m); var/=(N-1); sd[k]=sqrt(var);
        low[k]=1e100; high[k]=-1e100;
    }
    vector<array<double,4>> data(N);
    for(int i=0;i<N;i++){
        for(int k=0;k<4;k++){
            double scaled=(raw[i][k]-mean[k])/sd[k];
            data[i][k]=scaled;
            if(scaled<low[k]) low[k]=scaled;
            if(scaled>high[k]) high[k]=scaled;
        }
    }
    // species index: 0 setosa, 1 versicolor, 2 virginica (order by name check)
    vector<int> spIdx(N);
    for(int i=0;i<N;i++){
        if(species_raw[i]=="setosa") spIdx[i]=0;
        else if(species_raw[i]=="versicolor") spIdx[i]=1;
        else if(species_raw[i]=="virginica") spIdx[i]=2;
        else { cerr<<"unknown species "<<species_raw[i]<<"\n"; return 1; }
    }
    // Lists A and B indices
    vector<int> listA(N); iota(listA.begin(), listA.end(), 0);
    vector<int> listB=listA;
    vector<int> setosaIdx;
    for(int i=0;i<N;i++) if(spIdx[i]==0) setosaIdx.push_back(i);
    for(int rep=0; rep<3; rep++) for(int id: setosaIdx) listB.push_back(id);

    const int ROWS=8, COLS=5, NNODES=40;
    long long setosa_a=0, setosa_b=0, others_a=0, others_b=0;
    double qe_a_sum=0, qe_b_sum=0;
    int maps_with_more=0;
    vector<int> setosa_per_seed_a(21), setosa_per_seed_b(21);

    auto run_map = [&](long long seed, const vector<int>& lst, int &setosa_nodes, int &others_nodes, double &qe){
        RNG rng(seed);
        // weights [40][4]
        double w[40][4];
        for(int node=0; node<NNODES; node++){
            for(int k=0;k<4;k++){
                double u=rng.next();
                w[node][k]= low[k] + u*(high[k]-low[k]);
            }
        }
        int L=lst.size();
        for(int t=0; t<10000; t++){
            double u=rng.next();
            int idx = (int)floor(u * L);
            // clamp just in case (u<1 so idx<L)
            if(idx>=L) idx=L-1;
            int flowerIdx = lst[idx];
            // winner
            int winner=0; double best=1e100;
            for(int node=0; node<NNODES; node++){
                double dist=0;
                for(int k=0;k<4;k++){ double d=data[flowerIdx][k]-w[node][k]; dist+=d*d; }
                dist=sqrt(dist);
                if(dist<best-1e-12 || (dist<best && false)) {} // strict < for tie keep smaller
                if(dist < best){ best=dist; winner=node; }
            }
            double a = 0.5 - 0.49 * (double)t/9999.0;
            double s = 3.0 - 2.5 * (double)t/9999.0;
            int wr = winner / COLS;
            int wc = winner % COLS;
            for(int node=0; node<NNODES; node++){
                int r=node/COLS, c=node%COLS;
                double dr=(double)r-wr, dc=(double)c-wc;
                double d2=dr*dr+dc*dc;
                double h=exp(-d2/(2.0*s*s));
                double factor=a*h;
                for(int k=0;k<4;k++){
                    w[node][k] += factor * (data[flowerIdx][k] - w[node][k]);
                }
            }
        }
        // final assignment
        int counts[40][3]={};
        double qe_sum=0;
        for(int i=0;i<N;i++){
            int winner=0; double best=1e100;
            for(int node=0; node<NNODES; node++){
                double dist=0;
                for(int k=0;k<4;k++){ double d=data[i][k]-w[node][k]; dist+=d*d; }
                dist=sqrt(dist);
                if(dist<best){ best=dist; winner=node; }
            }
            qe_sum += best;
            counts[winner][spIdx[i]]++;
        }
        qe = qe_sum / N;
        setosa_nodes=0; others_nodes=0;
        for(int node=0; node<NNODES; node++){
            // find strictly maximal
            int bestSp=-1; int bestCnt=0; bool tie=false;
            for(int s=0;s<3;s++){
                if(counts[node][s]>bestCnt){ bestCnt=counts[node][s]; bestSp=s; tie=false; }
                else if(counts[node][s]==bestCnt){ tie=true; }
            }
            if(bestCnt==0 || tie) continue;
            if(bestSp==0) setosa_nodes++;
            else others_nodes++;
        }
    };

    for(int seed=1; seed<=20; seed++){
        int sa, oa, sb, ob; double qa, qb;
        run_map(seed, listA, sa, oa, qa);
        run_map(seed, listB, sb, ob, qb);
        setosa_per_seed_a[seed]=sa; setosa_per_seed_b[seed]=sb;
        setosa_a+=sa; others_a+=oa; setosa_b+=sb; others_b+=ob;
        qe_a_sum+=qa; qe_b_sum+=qb;
        if(sb>sa) maps_with_more++;
        cerr<<"seed "<<seed<<" A "<<sa<<" "<<oa<<" "<<qa<<" B "<<sb<<" "<<ob<<" "<<qb<<"\n";
    }
    double qe_a = qe_a_sum/20.0;
    double qe_b = qe_b_sum/20.0;
    // write results.json with full precision
    ofstream out("results.json");
    out<<fixed<<setprecision(17);
    out<<"{\n";
    out<<"  \"setosa_nodes_a\": "<<setosa_a<<",\n";
    out<<"  \"setosa_nodes_b\": "<<setosa_b<<",\n";
    out<<"  \"others_nodes_a\": "<<others_a<<",\n";
    out<<"  \"others_nodes_b\": "<<others_b<<",\n";
    out<<"  \"quantization_error_a\": "<<qe_a<<",\n";
    out<<"  \"quantization_error_b\": "<<qe_b<<",\n";
    out<<"  \"maps_with_more\": "<<maps_with_more<<"\n";
    out<<"}\n";
    cout<<"setosa_a="<<setosa_a<<" setosa_b="<<setosa_b<<" others_a="<<others_a<<" others_b="<<others_b<<" qe_a="<<qe_a<<" qe_b="<<qe_b<<" maps_with_more="<<maps_with_more<<"\n";
    return 0;
}
