#include <bits/stdc++.h>
using namespace std;

struct Map {
    int n; // square
    vector<vector<double>> nodes; // N x 64
};

vector<vector<double>> readData(){
    ifstream in("digits.csv");
    string line;
    getline(in, line); // header
    vector<vector<double>> data;
    while(getline(in, line)){
        if(line.empty()) continue;
        vector<double> row;
        row.reserve(64);
        stringstream ss(line);
        string tok;
        for(int k=0;k<64;k++){
            getline(ss, tok, ',');
            row.push_back(stod(tok));
        }
        data.push_back(move(row));
    }
    return data;
}

vector<vector<double>> initMap(int n, const vector<vector<double>>& pics){
    int N=n*n;
    vector<vector<double>> nodes(N, vector<double>(64));
    for(int i=0;i<N;i++){
        int idx = (int)((long long)i * (long long)pics.size() / N);
        nodes[i]=pics[idx];
    }
    return nodes;
}

// train one stage in place; returns work added
long long trainStage(vector<vector<double>>& nodes, int n, int R, double a, double b, const vector<vector<double>>& pics){
    int N=n*n;
    int P=pics.size();
    long long work=0;
    vector<int> winner(P);
    vector<double> dist2(N);
    // precompute grid distance squared between all pairs
    vector<vector<double>> gridD2(N, vector<double>(N));
    for(int i=0;i<N;i++) for(int j=0;j<N;j++){
        int dr = (i/n)-(j/n);
        int dc = (i%n)-(j%n);
        gridD2[i][j]= (double)(dr*dr+dc*dc);
    }
    for(int t=0;t<R;t++){
        double s = (R==1? a : a + (b-a)* (double)t/(double)(R-1));
        // winners
        for(int p=0;p<P;p++){
            double best=1e300; int bestIdx=0;
            for(int i=0;i<N;i++){
                double d2=0;
                const auto &nd=nodes[i];
                const auto &pc=pics[p];
                for(int k=0;k<64;k++){ double diff=nd[k]-pc[k]; d2+=diff*diff; }
                if(d2<best){ best=d2; bestIdx=i; }
            }
            winner[p]=bestIdx;
        }
        work += (long long)P * N;
        // simultaneous update: compute new nodes
        vector<vector<double>> newNodes(N, vector<double>(64,0.0));
        vector<double> weightSum(N,0.0);
        double denom = 2.0*s*s;
        for(int i=0;i<N;i++){
            // weights per picture depend on winner
            // accumulate
            for(int p=0;p<P;p++){
                int w=winner[p];
                double wgt = exp(-gridD2[i][w]/denom);
                weightSum[i]+=wgt;
                const auto &pc=pics[p];
                auto &acc=newNodes[i];
                for(int k=0;k<64;k++) acc[k]+=wgt*pc[k];
            }
            for(int k=0;k<64;k++) newNodes[i][k]/=weightSum[i];
        }
        nodes.swap(newNodes);
    }
    return work;
}

struct Eval { double error; int empty; };
Eval evaluate(const vector<vector<double>>& nodes, int n, const vector<vector<double>>& pics){
    int N=n*n; int P=pics.size();
    vector<char> won(N,0);
    double sum=0;
    for(int p=0;p<P;p++){
        double best=1e300; int bestIdx=0;
        for(int i=0;i<N;i++){
            double d2=0;
            for(int k=0;k<64;k++){ double diff=nodes[i][k]-pics[p][k]; d2+=diff*diff; }
            if(d2<best){ best=d2; bestIdx=i; }
        }
        won[bestIdx]=1;
        sum+=sqrt(best);
    }
    int empty=0; for(int i=0;i<N;i++) if(!won[i]) empty++;
    return {sum/P, empty};
}

int main(){
    auto pics=readData();
    // Normal
    auto nodesN = initMap(16, pics);
    long long workN = trainStage(nodesN,16,40,8.0,0.5,pics);
    auto evN = evaluate(nodesN,16,pics);
    // Rival
    auto nodesR = initMap(16, pics);
    long long workR = trainStage(nodesR,16,13,8.0,0.5,pics);
    auto evR = evaluate(nodesR,16,pics);
    // Growing
    auto nodesG = initMap(4, pics);
    long long workG = trainStage(nodesG,4,10,2.0,0.5,pics);
    // grow to 8
    {
        vector<vector<double>> newNodes(64, vector<double>(64));
        for(int r=0;r<8;r++) for(int c=0;c<8;c++){
            newNodes[r*8+c]=nodesG[(r/2)*4+(c/2)];
        }
        nodesG.swap(newNodes);
    }
    workG += trainStage(nodesG,8,10,2.0,0.5,pics);
    {
        vector<vector<double>> newNodes(256, vector<double>(64));
        for(int r=0;r<16;r++) for(int c=0;c<16;c++){
            newNodes[r*16+c]=nodesG[(r/2)*8+(c/2)];
        }
        nodesG.swap(newNodes);
    }
    workG += trainStage(nodesG,16,10,2.0,0.5,pics);
    auto evG = evaluate(nodesG,16,pics);

    ofstream out("results.json");
    out.setf(ios::fixed); out<<setprecision(17);
    // Use generic format for ints, high precision for doubles
    out.unsetf(ios::floatfield);
    out << "{\n";
    out << "  \"work_normal\": " << workN << ",\n";
    out << "  \"work_growing\": " << workG << ",\n";
    out << "  \"work_rival\": " << workR << ",\n";
    // print errors with 17 significant digits
    out << "  \"error_normal\": " << std::setprecision(17) << std::fixed << evN.error << ",\n";
    out << "  \"error_growing\": " << evG.error << ",\n";
    out << "  \"error_rival\": " << evR.error << ",\n";
    out << "  \"empty_normal\": " << evN.empty << ",\n";
    out << "  \"empty_growing\": " << evG.empty << ",\n";
    out << "  \"empty_rival\": " << evR.empty << "\n";
    out << "}\n";
    cerr << "workN="<<workN<<" workG="<<workG<<" workR="<<workR<<"\n";
    cerr << "errN="<<evN.error<<" errG="<<evG.error<<" errR="<<evR.error<<"\n";
    cerr << "emptyN="<<evN.empty<<" emptyG="<<evG.empty<<" emptyR="<<evR.empty<<"\n";
    return 0;
}
