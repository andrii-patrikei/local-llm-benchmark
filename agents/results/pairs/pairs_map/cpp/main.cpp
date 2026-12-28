#include <bits/stdc++.h>
using namespace std;

const double PI = acos(-1.0);
const int DIM = 243;
const int NODES = 25;

struct Recording {
    string child;
    int activity = 0;
    int task = 0;
    vector<array<double,6>> vals;
    vector<vector<double>> looks; // each 243
    vector<double> meanLook; // 243
};

int gridRow(int i){ return i/5; }
int gridCol(int i){ return i%5; }
double gridDistSq(int a,int b){
    double dr = (double)gridRow(a)-gridRow(b);
    double dc = (double)gridCol(a)-gridCol(b);
    return dr*dr+dc*dc;
}

// ---------- Jacobi eigensolver ----------
void jacobiEigen(const vector<double>& Ain, int n, vector<double>& evals, vector<double>& V){
    vector<double> A = Ain;
    V.assign((size_t)n*n, 0.0);
    for(int i=0;i<n;i++) V[(size_t)i*n+i]=1.0;
    for(int sweep=0; sweep<100; sweep++){
        double maxOff = 0.0;
        for(int p=0;p<n;p++) for(int q=p+1;q<n;q++) maxOff = max(maxOff, fabs(A[(size_t)p*n+q]));
        if(maxOff < 1e-12) break;
        for(int p=0;p<n;p++){
            for(int q=p+1;q<n;q++){
                double apq = A[(size_t)p*n+q];
                if(fabs(apq) < 1e-14) continue;
                double app = A[(size_t)p*n+p];
                double aqq = A[(size_t)q*n+q];
                double theta = 0.5*atan2(-2.0*apq, app-aqq);
                double c = cos(theta);
                double s = sin(theta);
                A[(size_t)p*n+p] = c*c*app - 2.0*c*s*apq + s*s*aqq;
                A[(size_t)q*n+q] = s*s*app + 2.0*c*s*apq + c*c*aqq;
                A[(size_t)p*n+q] = 0.0;
                A[(size_t)q*n+p] = 0.0;
                for(int r=0;r<n;r++){
                    if(r==p || r==q) continue;
                    double arp = A[(size_t)r*n+p];
                    double arq = A[(size_t)r*n+q];
                    double new_rp = c*arp - s*arq;
                    double new_rq = s*arp + c*arq;
                    A[(size_t)r*n+p] = new_rp;
                    A[(size_t)p*n+r] = new_rp;
                    A[(size_t)r*n+q] = new_rq;
                    A[(size_t)q*n+r] = new_rq;
                }
                for(int r=0;r<n;r++){
                    double vrp = V[(size_t)r*n+p];
                    double vrq = V[(size_t)r*n+q];
                    V[(size_t)r*n+p] = c*vrp - s*vrq;
                    V[(size_t)r*n+q] = s*vrp + c*vrq;
                }
            }
        }
    }
    evals.assign(n,0.0);
    for(int i=0;i<n;i++) evals[i]=A[(size_t)i*n+i];
}

vector<double> matrixInverse(const vector<double>& Ain, int n){
    int m = 2*n;
    vector<double> aug((size_t)n*m, 0.0);
    for(int i=0;i<n;i++){
        for(int j=0;j<n;j++) aug[(size_t)i*m+j]=Ain[(size_t)i*n+j];
        aug[(size_t)i*m+n+i]=1.0;
    }
    for(int col=0; col<n; col++){
        int piv = col;
        double best = fabs(aug[(size_t)col*m+col]);
        for(int r=col+1;r<n;r++){
            double v = fabs(aug[(size_t)r*m+col]);
            if(v>best){ best=v; piv=r; }
        }
        if(piv!=col) swap_ranges(&aug[(size_t)piv*m], &aug[(size_t)piv*m]+m, &aug[(size_t)col*m]);
        double pv = aug[(size_t)col*m+col];
        for(int j=0;j<m;j++) aug[(size_t)col*m+j] /= pv;
        for(int r=0;r<n;r++){
            if(r==col) continue;
            double f = aug[(size_t)r*m+col];
            if(f!=0.0){
                for(int j=0;j<m;j++) aug[(size_t)r*m+j] -= f * aug[(size_t)col*m+j];
            }
        }
    }
    vector<double> inv((size_t)n*n,0.0);
    for(int i=0;i<n;i++) for(int j=0;j<n;j++) inv[(size_t)i*n+j]=aug[(size_t)i*m+n+j];
    return inv;
}

vector<double> choleskyLower(const vector<double>& Ain, int n){
    vector<double> L((size_t)n*n, 0.0);
    for(int i=0;i<n;i++){
        for(int j=0;j<=i;j++){
            double s = Ain[(size_t)i*n+j];
            for(int k=0;k<j;k++) s -= L[(size_t)i*n+k]*L[(size_t)j*n+k];
            if(i==j){
                if(s<=0){
                    // numerical guard: should not happen for PD matrix
                    s = 1e-12;
                }
                L[(size_t)i*n+i]=sqrt(s);
            } else {
                L[(size_t)i*n+j]= s / L[(size_t)j*n+j];
            }
        }
    }
    return L;
}

// transform v -> C^T v where C lower, A=C C^T
vector<double> transformVec(const vector<double>& C, const vector<double>& v, int n){
    vector<double> u(n,0.0);
    for(int i=0;i<n;i++){
        double s=0.0;
        for(int k=i;k<n;k++) s += C[(size_t)k*n+i]*v[k];
        u[i]=s;
    }
    return u;
}

// ---------- Map training ----------
vector<vector<double>> trainMapEuclidean(const vector<vector<double>>& X){
    int N = (int)X.size();
    vector<vector<double>> nodes(NODES, vector<double>(DIM));
    for(int i=0;i<NODES;i++){
        int idx = (int)(( (long long)i * N) / 25);
        nodes[i]=X[idx];
    }
    vector<int> assign(N);
    vector<double> gridD2(NODES*NODES);
    for(int a=0;a<NODES;a++) for(int b=0;b<NODES;b++) gridD2[a*NODES+b]=gridDistSq(a,b);
    for(int t=0;t<50;t++){
        double s = 2.5 - 2.0*t/49.0;
        double denom = 2.0*s*s;
        #pragma omp parallel for schedule(static)
        for(int k=0;k<N;k++){
            int bestNode=0; double bestDist=1e300;
            for(int nd=0; nd<NODES; nd++){
                double d=0.0;
                const vector<double>& x=X[k];
                const vector<double>& w=nodes[nd];
                for(int ddim=0;ddim<DIM;ddim++){ double diff=x[ddim]-w[ddim]; d+=diff*diff; }
                if(d<bestDist){ bestDist=d; bestNode=nd; }
            }
            assign[k]=bestNode;
        }
        vector<vector<double>> newNodes(NODES, vector<double>(DIM,0.0));
        #pragma omp parallel for schedule(static)
        for(int i=0;i<NODES;i++){
            vector<double> acc(DIM,0.0);
            double wsum=0.0;
            for(int k=0;k<N;k++){
                double w = exp(-gridD2[i*NODES+assign[k]]/denom);
                wsum += w;
                const vector<double>& x=X[k];
                for(int ddim=0;ddim<DIM;ddim++) acc[ddim] += w*x[ddim];
            }
            for(int ddim=0;ddim<DIM;ddim++) newNodes[i][ddim]=acc[ddim]/wsum;
        }
        nodes.swap(newNodes);
    }
    return nodes;
}

vector<int> assignEuclidean(const vector<vector<double>>& X, const vector<vector<double>>& nodes){
    vector<int> out(X.size());
    #pragma omp parallel for schedule(static)
    for(size_t k=0;k<X.size();k++){
        int bestNode=0; double bestDist=1e300;
        for(int nd=0; nd<NODES; nd++){
            double d=0.0;
            for(int ddim=0;ddim<DIM;ddim++){ double diff=X[k][ddim]-nodes[nd][ddim]; d+=diff*diff; }
            if(d<bestDist){ bestDist=d; bestNode=nd; }
        }
        out[k]=bestNode;
    }
    return out;
}

vector<vector<double>> trainMapPairs(const vector<vector<double>>& X, const vector<double>& Cchol,
                                     const vector<vector<double>>& singleLooks, vector<int>& trainAssignOut, vector<int>& singleAssignOut){
    int N=(int)X.size();
    vector<vector<double>> Utr(N);
    #pragma omp parallel for schedule(static)
    for(int k=0;k<N;k++) Utr[k]=transformVec(Cchol, X[k], DIM);
    vector<vector<double>> nodes(NODES, vector<double>(DIM));
    for(int i=0;i<NODES;i++){
        int idx = (int)(((long long)i*N)/25);
        nodes[i]=X[idx];
    }
    vector<int> assign(N);
    vector<double> gridD2(NODES*NODES);
    for(int a=0;a<NODES;a++) for(int b=0;b<NODES;b++) gridD2[a*NODES+b]=gridDistSq(a,b);
    for(int t=0;t<50;t++){
        double s = 2.5 - 2.0*t/49.0;
        double denom = 2.0*s*s;
        vector<vector<double>> Unodes(NODES);
        #pragma omp parallel for schedule(static)
        for(int nd=0; nd<NODES; nd++) Unodes[nd]=transformVec(Cchol, nodes[nd], DIM);
        #pragma omp parallel for schedule(static)
        for(int k=0;k<N;k++){
            int bestNode=0; double bestDist=1e300;
            for(int nd=0; nd<NODES; nd++){
                double d=0.0;
                for(int ddim=0;ddim<DIM;ddim++){ double diff=Utr[k][ddim]-Unodes[nd][ddim]; d+=diff*diff; }
                if(d<bestDist){ bestDist=d; bestNode=nd; }
            }
            assign[k]=bestNode;
        }
        vector<vector<double>> newNodes(NODES, vector<double>(DIM,0.0));
        #pragma omp parallel for schedule(static)
        for(int i=0;i<NODES;i++){
            vector<double> acc(DIM,0.0);
            double wsum=0.0;
            for(int k=0;k<N;k++){
                double w = exp(-gridD2[i*NODES+assign[k]]/denom);
                wsum += w;
                const vector<double>& x=X[k];
                for(int ddim=0;ddim<DIM;ddim++) acc[ddim] += w*x[ddim];
            }
            for(int ddim=0;ddim<DIM;ddim++) newNodes[i][ddim]=acc[ddim]/wsum;
        }
        nodes.swap(newNodes);
    }
    // final assignments
    vector<vector<double>> Unodes(NODES);
    #pragma omp parallel for schedule(static)
    for(int nd=0; nd<NODES; nd++) Unodes[nd]=transformVec(Cchol, nodes[nd], DIM);
    trainAssignOut.assign(N,0);
    #pragma omp parallel for schedule(static)
    for(int k=0;k<N;k++){
        int bestNode=0; double bestDist=1e300;
        for(int nd=0; nd<NODES; nd++){
            double d=0.0;
            for(int ddim=0;ddim<DIM;ddim++){ double diff=Utr[k][ddim]-Unodes[nd][ddim]; d+=diff*diff; }
            if(d<bestDist){ bestDist=d; bestNode=nd; }
        }
        trainAssignOut[k]=bestNode;
    }
    singleAssignOut.assign(singleLooks.size(),0);
    #pragma omp parallel for schedule(static)
    for(size_t k=0;k<singleLooks.size();k++){
        vector<double> u = transformVec(Cchol, singleLooks[k], DIM);
        int bestNode=0; double bestDist=1e300;
        for(int nd=0; nd<NODES; nd++){
            double d=0.0;
            for(int ddim=0;ddim<DIM;ddim++){ double diff=u[ddim]-Unodes[nd][ddim]; d+=diff*diff; }
            if(d<bestDist){ bestDist=d; bestNode=nd; }
        }
        singleAssignOut[k]=bestNode;
    }
    return nodes;
}

vector<int> assignPairs(const vector<vector<double>>& X, const vector<vector<double>>& nodes, const vector<double>& Cchol){
    vector<vector<double>> Unodes(NODES);
    for(int nd=0; nd<NODES; nd++) Unodes[nd]=transformVec(Cchol, nodes[nd], DIM);
    vector<int> out(X.size());
    #pragma omp parallel for schedule(static)
    for(size_t k=0;k<X.size();k++){
        vector<double> u = transformVec(Cchol, X[k], DIM);
        int bestNode=0; double bestDist=1e300;
        for(int nd=0; nd<NODES; nd++){
            double d=0.0;
            for(int ddim=0;ddim<DIM;ddim++){ double diff=u[ddim]-Unodes[nd][ddim]; d+=diff*diff; }
            if(d<bestDist){ bestDist=d; bestNode=nd; }
        }
        out[k]=bestNode;
    }
    return out;
}

// ---------- Usual groups ----------
vector<int> usualGroups(const vector<vector<double>>& nodes){
    // pairwise distances
    double dist[25][25];
    for(int a=0;a<25;a++) for(int b=0;b<25;b++){
        double d=0.0;
        for(int dd=0;dd<DIM;dd++){ double diff=nodes[a][dd]-nodes[b][dd]; d+=diff*diff; }
        dist[a][b]=sqrt(d);
    }
    vector<vector<int>> groups;
    for(int i=0;i<25;i++) groups.push_back({i});
    while((int)groups.size()>7){
        sort(groups.begin(), groups.end(), [](const vector<int>& a, const vector<int>& b){ return a[0]<b[0]; });
        double bestVal=1e300; int bestA=-1,bestB=-1;
        for(int a=0;a<(int)groups.size();a++){
            for(int b=a+1;b<(int)groups.size();b++){
                double sum=0.0;
                for(int x: groups[a]) for(int y: groups[b]) sum += dist[x][y];
                double avg = sum / ((double)groups[a].size() * groups[b].size());
                if(avg < bestVal){ bestVal=avg; bestA=a; bestB=b; }
            }
        }
        vector<int> merged = groups[bestA];
        merged.insert(merged.end(), groups[bestB].begin(), groups[bestB].end());
        sort(merged.begin(), merged.end());
        groups.erase(groups.begin()+bestB);
        groups.erase(groups.begin()+bestA);
        groups.push_back(merged);
    }
    sort(groups.begin(), groups.end(), [](const vector<int>& a, const vector<int>& b){ return a[0]<b[0]; });
    vector<int> nodeGroup(25);
    for(int g=0;g<(int)groups.size();g++) for(int nd: groups[g]) nodeGroup[nd]=g;
    return nodeGroup;
}

// ---------- Pairs grouping helpers ----------
double infoFromNodeGroup(const vector<int>& nodeGroup, const vector<double>& J){
    int p=0;
    for(int v: nodeGroup) p=max(p, v+1);
    // groups are 0..6 fixed in local stage, but agglomerative uses sizes; use max+1, but for safety if p<7 use 7? 
    // Caller for agglomerative: groups are distinct labels 0..p-1 (contiguous). For local: 7 groups.
    // We detect: if caller wants 7, nodeGroup values in 0..6, p=7 unless a group empty and highest empty? Empty group could be highest id.
    // To be safe, info function used with explicit P parameter below.
    (void)p;
    return 0.0;
}
double infoWithP(const vector<int>& nodeGroup, int P, const vector<double>& J){
    vector<double> G((size_t)P*P, 0.0);
    for(int a=0;a<25;a++) for(int b=0;b<25;b++) G[(size_t)nodeGroup[a]*P+nodeGroup[b]] += J[(size_t)a*25+b];
    vector<double> r(P,0.0);
    for(int pp=0;pp<P;pp++){
        double s=0.0; for(int q=0;q<P;q++) s+=G[(size_t)pp*P+q];
        r[pp]=s;
    }
    double info=0.0;
    for(double v: G) if(v>0) info += v*log(v);
    for(double v: r) if(v>0) info -= 2.0 * v*log(v);
    return info;
}
double infoFromGroups(const vector<vector<int>>& groups, const vector<double>& J){
    int P=groups.size();
    vector<int> ng(25, -1);
    for(int g=0;g<P;g++) for(int nd: groups[g]) ng[nd]=g;
    return infoWithP(ng, P, J);
}

vector<int> pairsGroups(const vector<double>& J){
    vector<vector<int>> groups;
    for(int i=0;i<25;i++) groups.push_back({i});
    while((int)groups.size()>7){
        sort(groups.begin(), groups.end(), [](const vector<int>& a, const vector<int>& b){ return a[0]<b[0]; });
        double bestInfo = -1e300; int bestA=-1,bestB=-1;
        for(int a=0;a<(int)groups.size();a++){
            for(int b=a+1;b<(int)groups.size();b++){
                vector<vector<int>> trial = groups;
                vector<int> merged = trial[a];
                merged.insert(merged.end(), trial[b].begin(), trial[b].end());
                sort(merged.begin(), merged.end());
                trial.erase(trial.begin()+b);
                trial.erase(trial.begin()+a);
                trial.push_back(merged);
                double inf = infoFromGroups(trial, J);
                if(inf > bestInfo){ bestInfo=inf; bestA=a; bestB=b; }
            }
        }
        vector<int> merged = groups[bestA];
        merged.insert(merged.end(), groups[bestB].begin(), groups[bestB].end());
        sort(merged.begin(), merged.end());
        groups.erase(groups.begin()+bestB);
        groups.erase(groups.begin()+bestA);
        groups.push_back(merged);
    }
    sort(groups.begin(), groups.end(), [](const vector<int>& a, const vector<int>& b){ return a[0]<b[0]; });
    vector<int> nodeGroup(25);
    for(int g=0;g<7;g++) for(int nd: groups[g]) nodeGroup[nd]=g;
    double curInfo = infoWithP(nodeGroup, 7, J);
    while(true){
        bool changed=false;
        for(int node=0; node<25; node++){
            for(int g=0; g<7; g++){
                if(nodeGroup[node]==g) continue;
                vector<int> trial = nodeGroup;
                trial[node]=g;
                double inf = infoWithP(trial, 7, J);
                if(inf > curInfo + 1e-12){
                    nodeGroup = trial;
                    curInfo = inf;
                    changed = true;
                }
            }
        }
        if(!changed) break;
    }
    return nodeGroup;
}

// majority evaluation
pair<int,int> evaluate(const vector<int>& trainAssign, const vector<int>& trainTasks,
                       const vector<int>& testAssign, const vector<int>& testTasks,
                       const vector<int>& nodeGroup){
    // by node
    vector<vector<int>> cntNode(25);
    // count tasks: use map task->count per node via unordered? tasks small
    vector<map<int,int>> cn(25), cg(7);
    for(size_t k=0;k<trainAssign.size();k++){
        cn[trainAssign[k]][trainTasks[k]]++;
        cg[nodeGroup[trainAssign[k]]][trainTasks[k]]++;
    }
    auto majority = [&](map<int,int>& m)->int{
        if(m.empty()) return -1;
        int bestTask=-1; int bestCnt=-1;
        // iterate in increasing task order (map ordered)
        for(auto &kv: m){ if(kv.second > bestCnt){ bestCnt=kv.second; bestTask=kv.first; } }
        return bestTask;
    };
    int correctNode=0, correctGroup=0;
    for(size_t k=0;k<testAssign.size();k++){
        int predN = majority(cn[testAssign[k]]);
        if(predN==testTasks[k]) correctNode++;
        int predG = majority(cg[nodeGroup[testAssign[k]]]);
        if(predG==testTasks[k]) correctGroup++;
    }
    return {correctNode, correctGroup};
}

int main(){
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    // Read CSV
    ifstream in("movement_raw.csv");
    if(!in){ cerr<<"cannot open\n"; return 1; }
    string line;
    if(!getline(in,line)) return 1;
    vector<Recording> recs;
    Recording cur; bool have=false;
    auto flush = [&](){
        if(have){
            if(cur.activity==8) cur.task=2; else cur.task=cur.activity;
            recs.push_back(std::move(cur));
            have=false;
        }
    };
    while(getline(in,line)){
        if(line.empty()) continue;
        // parse: child,activity,6 numbers
        // find commas
        vector<string> parts;
        size_t start=0;
        while(true){
            size_t pos=line.find(',', start);
            if(pos==string::npos){ parts.push_back(line.substr(start)); break; }
            parts.push_back(line.substr(start, pos-start));
            start=pos+1;
        }
        if(parts.size()!=8) continue;
        string child = parts[0];
        int act = stoi(parts[1]);
        if(!have || cur.child!=child || cur.activity!=act){
            flush();
            cur = Recording();
            cur.child=child; cur.activity=act; have=true;
        }
        array<double,6> v;
        for(int c=0;c<6;c++) v[c]=stod(parts[2+c]);
        cur.vals.push_back(v);
    }
    flush();
    cerr<<"recordings: "<<recs.size()<<"\n";

    // Precompute H, cos/sin
    vector<double> H(400);
    double sumH2=0.0;
    for(int i=0;i<400;i++){ H[i]=0.5-0.5*cos(2.0*PI*i/400.0); sumH2+=H[i]*H[i]; }
    double cosTab[400][40], sinTab[400][40];
    for(int i=0;i<400;i++) for(int j=1;j<=40;j++){
        double ang = 2.0*PI*i*j/400.0;
        cosTab[i][j-1]=cos(ang);
        sinTab[i][j-1]=sin(ang);
    }
    long long totalLooks=0;
    for(auto &r: recs){
        int n = (int)r.vals.size();
        vector<int> starts;
        for(int s=0; s+400<=n; s+=200) starts.push_back(s);
        for(int st: starts){
            vector<double> look(DIM);
            for(int ch=0; ch<6; ch++){
                double mean=0.0;
                for(int i=0;i<400;i++) mean += r.vals[st+i][ch];
                mean/=400.0;
                double y[400];
                for(int i=0;i<400;i++) y[i]=(r.vals[st+i][ch]-mean)*H[i];
                for(int j=0;j<40;j++){
                    double re=0.0, im=0.0;
                    for(int i=0;i<400;i++){ re += y[i]*cosTab[i][j]; im -= y[i]*sinTab[i][j]; }
                    double mag2 = re*re + im*im;
                    look[ch*40+j] = log10(mag2/(100.0*sumH2) + 0.000001);
                }
            }
            for(int ch=0; ch<3; ch++){
                double mean=0.0;
                for(int i=0;i<400;i++) mean += r.vals[st+i][ch];
                mean/=400.0;
                look[240+ch]=mean;
            }
            r.looks.push_back(look);
        }
        totalLooks += r.looks.size();
        // mean look
        r.meanLook.assign(DIM,0.0);
        for(auto &lk: r.looks) for(int d=0;d<DIM;d++) r.meanLook[d]+=lk[d];
        if(!r.looks.empty()) for(int d=0;d<DIM;d++) r.meanLook[d]/= (double)r.looks.size();
    }
    cerr<<"looks: "<<totalLooks<<"\n";

    // sorted children
    vector<string> childNames;
    {
        set<string> s; for(auto &r: recs) s.insert(r.child);
        childNames.assign(s.begin(), s.end());
    }
    unordered_map<string,int> childIdx;
    for(int i=0;i<(int)childNames.size();i++) childIdx[childNames[i]]=i;
    vector<int> recChildIdx(recs.size());
    for(size_t i=0;i<recs.size();i++) recChildIdx[i]=childIdx[recs[i].child];

    long long usualNodeTot=0, usualGroupTot=0, pairsNodeTot=0, pairsGroupTot=0;
    vector<double> lastKappas;
    vector<int> usualGroupsFold0, pairsGroupsFold0;

    for(int fold=0; fold<9; fold++){
        vector<int> trainIdx, testIdx;
        for(size_t i=0;i<recs.size();i++){
            if(recChildIdx[i]%9==fold) testIdx.push_back((int)i);
            else trainIdx.push_back((int)i);
        }
        int N = trainIdx.size();
        cerr<<"fold "<<fold<<" N="<<N<<" test="<<testIdx.size()<<"\n";
        // scaling from train mean looks
        vector<double> mean(DIM,0.0);
        for(int idx: trainIdx) for(int d=0;d<DIM;d++) mean[d]+=recs[idx].meanLook[d];
        for(int d=0;d<DIM;d++) mean[d]/=N;
        vector<double> sd(DIM,0.0);
        for(int idx: trainIdx) for(int d=0;d<DIM;d++){ double diff=recs[idx].meanLook[d]-mean[d]; sd[d]+=diff*diff; }
        for(int d=0;d<DIM;d++) sd[d]=sqrt(sd[d]/(N-1));
        auto scaleVec = [&](const vector<double>& v){
            vector<double> out(DIM);
            for(int d=0;d<DIM;d++) out[d]=(v[d]-mean[d])/sd[d];
            return out;
        };
        vector<vector<double>> Xtrain(N), Xtest(testIdx.size());
        for(int i=0;i<N;i++) Xtrain[i]=scaleVec(recs[trainIdx[i]].meanLook);
        for(size_t i=0;i<testIdx.size();i++) Xtest[i]=scaleVec(recs[testIdx[i]].meanLook);
        vector<int> trainTasks(N), testTasks(testIdx.size());
        for(int i=0;i<N;i++) trainTasks[i]=recs[trainIdx[i]].task;
        for(size_t i=0;i<testIdx.size();i++) testTasks[i]=recs[testIdx[i]].task;
        vector<int> trainChild(N);
        for(int i=0;i<N;i++) trainChild[i]=recChildIdx[trainIdx[i]];

        // single looks of training
        vector<vector<double>> singleLooks;
        vector<int> singleRecPos; // position in trainIdx
        vector<vector<int>> recSinglePositions(N); // indices into singleLooks
        for(int i=0;i<N;i++){
            for(auto &lk: recs[trainIdx[i]].looks){
                recSinglePositions[i].push_back((int)singleLooks.size());
                singleLooks.push_back(scaleVec(lk));
                singleRecPos.push_back(i);
            }
        }
        int L = singleLooks.size();

        // ---- Usual map ----
        auto nodesU = trainMapEuclidean(Xtrain);
        auto assignTrainU = assignEuclidean(Xtrain, nodesU);
        auto assignTestU = assignEuclidean(Xtest, nodesU);
        auto groupsU = usualGroups(nodesU);
        auto evU = evaluate(assignTrainU, trainTasks, assignTestU, testTasks, groupsU);
        usualNodeTot += evU.first;
        usualGroupTot += evU.second;
        if(fold==0) usualGroupsFold0 = groupsU;
        cerr<<" usual node="<<evU.first<<" group="<<evU.second<<"\n";

        // ---- Pairs map: matrices T, I, S ----
        // T covariance
        vector<double> T((size_t)DIM*DIM,0.0);
        {
            // mean of Xtrain
            vector<double> m(DIM,0.0);
            for(auto &x: Xtrain) for(int d=0;d<DIM;d++) m[d]+=x[d];
            for(int d=0;d<DIM;d++) m[d]/=N;
            for(auto &x: Xtrain){
                vector<double> diff(DIM);
                for(int d=0;d<DIM;d++) diff[d]=x[d]-m[d];
                for(int i=0;i<DIM;i++) for(int j=i;j<DIM;j++){
                    double v=diff[i]*diff[j];
                    T[(size_t)i*DIM+j]+=v;
                    if(j!=i) T[(size_t)j*DIM+i]+=v;
                }
            }
            double scale=1.0/(N-1);
            for(auto &v: T) v*=scale;
        }
        // I
        vector<double> Imat((size_t)DIM*DIM,0.0);
        {
            // group train positions by child
            map<int, vector<int>> byChild;
            for(int i=0;i<N;i++) byChild[trainChild[i]].push_back(i);
            for(auto &kv: byChild){
                vector<double> mc(DIM,0.0);
                for(int pos: kv.second) for(int d=0;d<DIM;d++) mc[d]+=Xtrain[pos][d];
                for(int d=0;d<DIM;d++) mc[d]/=kv.second.size();
                for(int pos: kv.second){
                    vector<double> diff(DIM);
                    for(int d=0;d<DIM;d++) diff[d]=Xtrain[pos][d]-mc[d];
                    for(int i=0;i<DIM;i++) for(int j=i;j<DIM;j++){
                        double v=diff[i]*diff[j];
                        Imat[(size_t)i*DIM+j]+=v;
                        if(j!=i) Imat[(size_t)j*DIM+i]+=v;
                    }
                }
            }
            double scale=1.0/(N-48);
            for(auto &v: Imat) v*=scale;
        }
        // S
        vector<double> Smat((size_t)DIM*DIM,0.0);
        {
            for(size_t li=0; li<singleLooks.size(); li++){
                int rp = singleRecPos[li];
                vector<double> diff(DIM);
                for(int d=0;d<DIM;d++) diff[d]=singleLooks[li][d]-Xtrain[rp][d];
                for(int i=0;i<DIM;i++) for(int j=i;j<DIM;j++){
                    double v=diff[i]*diff[j];
                    Smat[(size_t)i*DIM+j]+=v;
                    if(j!=i) Smat[(size_t)j*DIM+i]+=v;
                }
            }
            double scale = (double)N / ((double)(L-N) * (double)L);
            for(auto &v: Smat) v*=scale;
        }

        vector<double> kappas;
        vector<vector<double>> finalNodesP;
        vector<int> finalTrainAssignP, finalGroupsP;
        vector<double> finalCchol;
        for(int round=0; round<3; round++){
            double kappa;
            if(round==0) kappa=1.0;
            else if(round==1) kappa=kappas[0];
            else kappa=(kappas[0]+kappas[1])/2.0;
            cerr<<" fold "<<fold<<" round "<<round<<" kappa="<<kappa<<"\n";
            // Build Amat = T - kappa*I
            vector<double> Amat((size_t)DIM*DIM);
            for(size_t i=0;i<Amat.size();i++) Amat[i]=T[i]-kappa*Imat[i];
            vector<double> evals; vector<double> V;
            jacobiEigen(Amat, DIM, evals, V);
            vector<double> clipped((size_t)DIM*DIM,0.0);
            for(int i=0;i<DIM;i++) for(int j=0;j<DIM;j++){
                double s=0.0;
                for(int k=0;k<DIM;k++){
                    double lam = evals[k]>0 ? evals[k] : 0.0;
                    s += V[(size_t)i*DIM+k]*lam*V[(size_t)j*DIM+k];
                }
                clipped[(size_t)i*DIM+j]=s;
            }
            // symmetrize
            for(int i=0;i<DIM;i++) for(int j=0;j<DIM;j++){
                double v=0.5*(clipped[(size_t)i*DIM+j]+clipped[(size_t)j*DIM+i]);
                clipped[(size_t)i*DIM+j]=v;
            }
            vector<double> Rmat = clipped;
            for(size_t i=0;i<Rmat.size();i++) Rmat[i]+=Smat[i];
            double trace=0.0; for(int i=0;i<DIM;i++) trace+=Rmat[(size_t)i*DIM+i];
            double diagAdd = 0.03*(trace/DIM);
            for(int i=0;i<DIM;i++) Rmat[(size_t)i*DIM+i]+=diagAdd;
            vector<double> invR = matrixInverse(Rmat, DIM);
            vector<double> Cchol = choleskyLower(invR, DIM);
            vector<int> trainAssign, singleAssign;
            auto nodesP = trainMapPairs(Xtrain, Cchol, singleLooks, trainAssign, singleAssign);
            // C matrix
            vector<double> Cmat((size_t)25*25,0.0);
            for(int rp=0; rp<N; rp++){
                int n = recSinglePositions[rp].size();
                if(n<2) continue;
                vector<int> v(25,0);
                for(int pos: recSinglePositions[rp]) v[singleAssign[pos]]++;
                double denom = (double)n*(n-1);
                for(int a=0;a<25;a++) for(int b=0;b<25;b++){
                    double add=0.0;
                    if(a==b) add = (double)v[a]*(v[a]-1)/denom;
                    else add = (double)v[a]*v[b]/denom;
                    Cmat[(size_t)a*25+b]+=add;
                }
            }
            // D node-node
            vector<vector<double>> Unodes(25);
            for(int nd=0; nd<25; nd++) Unodes[nd]=transformVec(Cchol, nodesP[nd], DIM);
            double Dmat[25][25];
            for(int a=0;a<25;a++) for(int b=0;b<25;b++){
                double d=0.0; for(int dd=0;dd<DIM;dd++){ double diff=Unodes[a][dd]-Unodes[b][dd]; d+=diff*diff; }
                Dmat[a][b]=d;
            }
            vector<double> mins;
            for(int a=0;a<25;a++){
                double mn=1e300; for(int b=0;b<25;b++) if(b!=a) mn=min(mn, Dmat[a][b]);
                mins.push_back(mn);
            }
            sort(mins.begin(), mins.end());
            double h = mins[12];
            vector<double> Kmat((size_t)25*25,0.0);
            vector<int> cntNode(25,0);
            for(int nd: trainAssign) cntNode[nd]++;
            for(int a=0;a<25;a++){
                for(int b=0;b<25;b++){
                    if(a!=b) Kmat[(size_t)a*25+b]=exp(-Dmat[a][b]/(2.0*h));
                }
            }
            for(int a=0;a<25;a++){
                double rowSum=0.0; for(int b=0;b<25;b++) rowSum+=Kmat[(size_t)a*25+b];
                double factor = (cntNode[a]+0.000000001)/rowSum;
                for(int b=0;b<25;b++) Kmat[(size_t)a*25+b]*=factor;
            }
            vector<double> K2 = Kmat;
            for(int a=0;a<25;a++) for(int b=0;b<25;b++) K2[(size_t)a*25+b] = Kmat[(size_t)a*25+b] + Kmat[(size_t)b*25+a];
            Kmat.swap(K2);
            double sumC=0.0, sumK=0.0;
            for(double v: Cmat) sumC+=v;
            for(double v: Kmat) sumK+=v;
            vector<double> Jmat((size_t)25*25);
            for(size_t i=0;i<Jmat.size();i++) Jmat[i]= Cmat[i]/sumC + 0.2*Kmat[i]/sumK;
            vector<double> Jsym((size_t)25*25);
            for(int a=0;a<25;a++) for(int b=0;b<25;b++) Jsym[(size_t)a*25+b]=0.5*(Jmat[(size_t)a*25+b]+Jmat[(size_t)b*25+a]);
            double sumJ=0.0; for(double v: Jsym) sumJ+=v;
            for(auto &v: Jsym) v/=sumJ;
            vector<int> groupsP = pairsGroups(Jsym);
            // kappa new
            long long diffTot=0, diffSame=0, withinTot=0, withinSame=0;
            for(int p=0;p<N;p++) for(int q=p+1;q<N;q++){
                bool sameGroup = groupsP[trainAssign[p]]==groupsP[trainAssign[q]];
                if(trainChild[p]==trainChild[q]){
                    withinTot++; if(sameGroup) withinSame++;
                } else {
                    diffTot++; if(sameGroup) diffSame++;
                }
            }
            double shareDiff = (double)diffSame/diffTot;
            double shareWithin = (double)withinSame/withinTot;
            double k = (1.0-shareDiff) / max(0.2, 1.0-shareWithin);
            kappas.push_back(k);
            cerr<<"  k="<<k<<"\n";
            if(round==2){
                finalNodesP=nodesP;
                finalTrainAssignP=trainAssign;
                finalGroupsP=groupsP;
                finalCchol=Cchol;
            }
        }
        double lastKappa = (kappas[0]+kappas[1]+kappas[2])/3.0;
        lastKappas.push_back(lastKappa);
        auto assignTestP = assignPairs(Xtest, finalNodesP, finalCchol);
        auto evP = evaluate(finalTrainAssignP, trainTasks, assignTestP, testTasks, finalGroupsP);
        pairsNodeTot += evP.first;
        pairsGroupTot += evP.second;
        if(fold==0) pairsGroupsFold0 = finalGroupsP;
        cerr<<" pairs node="<<evP.first<<" group="<<evP.second<<" lastKappa="<<lastKappa<<"\n";
    }
    double kappaMean=0.0; for(double v: lastKappas) kappaMean+=v;
    kappaMean/=lastKappas.size();
    // write results.json
    ofstream out("results.json");
    out<<"{\n";
    out<<"  \"looks\": "<<totalLooks<<",\n";
    out<<"  \"usual_by_node\": "<<usualNodeTot<<",\n";
    out<<"  \"usual_by_group\": "<<usualGroupTot<<",\n";
    out<<"  \"pairs_by_node\": "<<pairsNodeTot<<",\n";
    out<<"  \"pairs_by_group\": "<<pairsGroupTot<<",\n";
    out<<"  \"kappa\": "<<setprecision(17)<<kappaMean<<",\n";
    out<<"  \"usual_groups_fold0\": [";
    for(int i=0;i<(int)usualGroupsFold0.size();i++){ if(i) out<<", "; out<<usualGroupsFold0[i]; }
    out<<"],\n";
    out<<"  \"pairs_groups_fold0\": [";
    for(int i=0;i<(int)pairsGroupsFold0.size();i++){ if(i) out<<", "; out<<pairsGroupsFold0[i]; }
    out<<"]\n";
    out<<"}\n";
    cerr<<"done\n";
    return 0;
}
