#include <bits/stdc++.h>
using namespace std;

struct Rec {
    string child;
    int task;
    vector<double> feat; // raw 27
    vector<double> scaled;
};

vector<vector<string>> parseCSV(const string& path){
    ifstream in(path, ios::binary);
    string content((istreambuf_iterator<char>(in)), istreambuf_iterator<char>());
    vector<vector<string>> rows;
    vector<string> row;
    string field;
    bool inQuotes=false;
    bool fieldStarted=false;
    for(size_t i=0;i<content.size();){
        char c=content[i];
        if(inQuotes){
            if(c=='"'){
                if(i+1<content.size() && content[i+1]=='"'){ field.push_back('"'); i+=2; }
                else { inQuotes=false; i++; }
            } else { field.push_back(c); i++; }
        } else {
            if(c=='"'){
                if(!fieldStarted){ inQuotes=true; fieldStarted=true; }
                else { field.push_back(c); }
                i++;
            } else if(c==','){
                row.push_back(field); field.clear(); fieldStarted=false; i++;
            } else if(c=='\r'){
                if(i+1<content.size() && content[i+1]=='\n') i++;
                row.push_back(field); field.clear(); fieldStarted=false;
                rows.push_back(row); row.clear(); i++;
            } else if(c=='\n'){
                row.push_back(field); field.clear(); fieldStarted=false;
                rows.push_back(row); row.clear(); i++;
            } else { field.push_back(c); fieldStarted=true; i++; }
        }
    }
    if(!field.empty() || !row.empty() || fieldStarted){
        row.push_back(field);
        rows.push_back(row);
    }
    return rows;
}

double distVec(const vector<double>& a, const vector<double>& b){
    double s=0;
    for(size_t k=0;k<a.size();k++){ double d=a[k]-b[k]; s+=d*d; }
    return sqrt(s);
}

vector<vector<double>> trainSOM(const vector<Rec>& recs, const vector<int>& idx){
    int n = idx.size();
    int D = 27;
    vector<vector<double>> nodes(25, vector<double>(D));
    for(int i=0;i<25;i++){
        int recIdx = idx[ (long long)i * n / 25 ];
        nodes[i]=recs[recIdx].scaled;
    }
    vector<int> winner(n);
    for(int t=0;t<50;t++){
        double s = 2.5 - 2.0 * t / 49.0;
        // winners
        for(int j=0;j<n;j++){
            int best=-1; double bestd=1e300;
            for(int i=0;i<25;i++){
                double d=distVec(nodes[i], recs[idx[j]].scaled);
                if(d<bestd-1e-12 || (fabs(d-bestd)<=1e-12 && i<best)){
                    // Actually tie handling: strictly smaller, and if equal keep smaller i.
                    // Since iterating i increasing, only replace on d < bestd (with epsilon? No, exact)
                    // Use exact comparison below.
                }
            }
            // redo exact
            best=-1; bestd=1e300;
            for(int i=0;i<25;i++){
                double d=distVec(nodes[i], recs[idx[j]].scaled);
                if(best==-1 || d < bestd){ best=i; bestd=d; }
            }
            winner[j]=best;
        }
        vector<vector<double>> newNodes(25, vector<double>(D,0.0));
        vector<double> denom(25,0.0);
        for(int j=0;j<n;j++){
            int w=winner[j];
            int wr=w/5, wc=w%5;
            for(int i=0;i<25;i++){
                int ir=i/5, ic=i%5;
                double dr=ir-wr, dc=ic-wc;
                double d2=dr*dr+dc*dc;
                double weight = exp(-d2/(2*s*s));
                denom[i]+=weight;
                for(int k=0;k<D;k++) newNodes[i][k]+=weight*recs[idx[j]].scaled[k];
            }
        }
        for(int i=0;i<25;i++) for(int k=0;k<D;k++) newNodes[i][k]/=denom[i];
        nodes=newNodes;
    }
    return nodes;
}

int winnerOf(const vector<double>& x, const vector<vector<double>>& nodes){
    int best=-1; double bestd=1e300;
    for(int i=0;i<25;i++){
        double d=distVec(nodes[i], x);
        if(best==-1 || d<bestd){ best=i; bestd=d; }
    }
    return best;
}
pair<int,int> bestTwo(const vector<double>& x, const vector<vector<double>>& nodes){
    vector<pair<double,int>> v;
    for(int i=0;i<25;i++) v.push_back({distVec(nodes[i],x), i});
    sort(v.begin(), v.end(), [](auto &a, auto &b){
        if(a.first!=b.first) return a.first<b.first;
        return a.second<b.second;
    });
    return {v[0].second, v[1].second};
}
bool neighbours(int a, int b){
    int ar=a/5, ac=a%5, br=b/5, bc=b%5;
    return abs(ar-br)<=1 && abs(ac-bc)<=1 && !(ar==br && ac==bc);
}

int majorityTask(const vector<int>& counts){ // 1-indexed tasks 1..7, counts size 8
    int bestTask=-1; int bestCnt=-1;
    for(int t=1;t<=7;t++){
        if(counts[t]>bestCnt){ bestCnt=counts[t]; bestTask=t; }
    }
    if(bestCnt==0) return -1;
    return bestTask;
}

int main(){
    auto rows = parseCSV("movement.csv");
    vector<Rec> recs;
    for(size_t r=1;r<rows.size();r++){
        if(rows[r].size()<29) continue;
        Rec rec; rec.child=rows[r][0]; rec.task=stoi(rows[r][1]);
        rec.feat.resize(27);
        for(int k=0;k<27;k++) rec.feat[k]=stod(rows[r][2+k]);
        recs.push_back(rec);
    }
    // scaling per child
    map<string, vector<int>> byChild;
    for(int i=0;i<(int)recs.size();i++) byChild[recs[i].child].push_back(i);
    for(auto &kv: byChild){
        auto &ids=kv.second;
        int m=ids.size();
        vector<double> mean(27,0.0);
        for(int id: ids) for(int k=0;k<27;k++) mean[k]+=recs[id].feat[k]/m;
        vector<double> sd(27,0.0);
        for(int k=0;k<27;k++){
            double ss=0;
            for(int id: ids){ double d=recs[id].feat[k]-mean[k]; ss+=d*d; }
            sd[k]= (m>1)? sqrt(ss/(m-1)) : 0.0;
        }
        for(int id: ids){
            recs[id].scaled.resize(27);
            for(int k=0;k<27;k++) recs[id].scaled[k]= (sd[k]==0.0)? 0.0 : (recs[id].feat[k]-mean[k])/sd[k];
        }
    }

    // Part1
    vector<int> allIdx;
    for(int i=0;i<(int)recs.size();i++) allIdx.push_back(i);
    auto nodes1 = trainSOM(recs, allIdx);
    double qsum=0; int topoBad=0; vector<int> winCounts(25,0);
    for(int id: allIdx){
        auto bt=bestTwo(recs[id].scaled, nodes1);
        qsum+=distVec(nodes1[bt.first], recs[id].scaled);
        if(!neighbours(bt.first, bt.second)) topoBad++;
        winCounts[bt.first]++;
    }
    double quant = qsum / recs.size();
    double topo = (double)topoBad / recs.size();
    int emptyNodes=0; for(int c: winCounts) if(c==0) emptyNodes++;

    // Part2 folds
    vector<string> sortedNames;
    for(auto &kv: byChild) sortedNames.push_back(kv.first);
    sort(sortedNames.begin(), sortedNames.end());
    int right_by_node=0, right_by_group=0;

    for(int fold=0; fold<9; fold++){
        vector<int> trainIdx, testIdx;
        for(int ci=0; ci<(int)sortedNames.size(); ci++){
            if(ci%9==fold){
                for(int id: byChild[sortedNames[ci]]) testIdx.push_back(id);
            } else {
                for(int id: byChild[sortedNames[ci]]) trainIdx.push_back(id);
            }
        }
        // trainIdx should be in original file order: byChild iteration by sorted names may not preserve file order across children.
        // Sort trainIdx and testIdx by original index (file order)
        sort(trainIdx.begin(), trainIdx.end());
        sort(testIdx.begin(), testIdx.end());
        auto nodes = trainSOM(recs, trainIdx);

        // node majority
        vector<array<int,8>> nodeCounts(25);
        for(auto &a: nodeCounts) a.fill(0);
        for(int id: trainIdx){
            int w=winnerOf(recs[id].scaled, nodes);
            nodeCounts[w][recs[id].task]++;
        }
        vector<int> nodeTask(25);
        for(int i=0;i<25;i++) nodeTask[i]=majorityTask(vector<int>(nodeCounts[i].begin(), nodeCounts[i].end()));

        // grouping
        vector<vector<int>> clusters;
        for(int i=0;i<25;i++) clusters.push_back({i});
        while((int)clusters.size()>7){
            double bestAvg=1e300;
            pair<int,int> bestPair{-1,-1}; // cluster indices
            pair<int,int> bestMinPair{INT_MAX, INT_MAX};
            for(size_t a=0;a<clusters.size();a++){
                for(size_t b=a+1;b<clusters.size();b++){
                    double sum=0; int cnt=0;
                    for(int u: clusters[a]) for(int v: clusters[b]){ sum+=distVec(nodes[u], nodes[v]); cnt++; }
                    double avg=sum/cnt;
                    int minA=*min_element(clusters[a].begin(), clusters[a].end());
                    int minB=*min_element(clusters[b].begin(), clusters[b].end());
                    pair<int,int> mp = minA<minB ? pair<int,int>{minA,minB} : pair<int,int>{minB,minA};
                    if(avg < bestAvg - 1e-12 || (fabs(avg-bestAvg)<=1e-12 && mp < bestMinPair)){
                        bestAvg=avg; bestPair={(int)a,(int)b}; bestMinPair=mp;
                    }
                }
            }
            vector<int> merged = clusters[bestPair.first];
            merged.insert(merged.end(), clusters[bestPair.second].begin(), clusters[bestPair.second].end());
            sort(merged.begin(), merged.end());
            vector<vector<int>> newClusters;
            for(size_t a=0;a<clusters.size();a++){
                if((int)a==bestPair.first || (int)a==bestPair.second) continue;
                newClusters.push_back(clusters[a]);
            }
            newClusters.push_back(merged);
            clusters=newClusters;
        }
        // map node -> cluster index
        vector<int> nodeToGroup(25,-1);
        for(size_t g=0;g<clusters.size();g++) for(int n: clusters[g]) nodeToGroup[n]=(int)g;
        vector<vector<int>> groupCounts(clusters.size(), vector<int>(8,0));
        for(int id: trainIdx){
            int w=winnerOf(recs[id].scaled, nodes);
            groupCounts[nodeToGroup[w]][recs[id].task]++;
        }
        vector<int> groupTask(clusters.size());
        for(size_t g=0;g<clusters.size();g++) groupTask[g]=majorityTask(groupCounts[g]);

        for(int id: testIdx){
            int w=winnerOf(recs[id].scaled, nodes);
            if(nodeTask[w]!=-1 && nodeTask[w]==recs[id].task) right_by_node++;
            int gt=groupTask[nodeToGroup[w]];
            if(gt!=-1 && gt==recs[id].task) right_by_group++;
        }
    }

    ofstream out("results.json");
    out.setf(ios::fixed); out<<setprecision(17);
    // Need integers as integers; use separate formatting
    // Build manually
    ostringstream oss;
    oss.setf(ios::fixed); oss<<setprecision(17);
    string quantStr=oss.str();
    // Instead do direct
    out.clear(); // not needed
    // Rewrite file cleanly
    ofstream o2("results.json");
    o2<<"{\n";
    o2<<"  \"quantization_error\": "<<setprecision(17)<<quant<<"\n";
    o2<<"  \"topographic_error\": "<<setprecision(17)<<topo<<"\n";
    o2<<"  \"empty_nodes\": "<<emptyNodes<<"\n";
    o2<<"  \"right_by_node\": "<<right_by_node<<"\n";
    o2<<"  \"right_by_group\": "<<right_by_group<<"\n";
    o2<<"}";
    return 0;
}
