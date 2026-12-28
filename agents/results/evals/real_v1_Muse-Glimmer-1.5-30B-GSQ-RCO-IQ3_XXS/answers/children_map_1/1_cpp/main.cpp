#include <bits/stdc++.h>
using namespace std;
const int D=27, NODES=25, GRID=5;

struct Rec{ string child; int task; vector<double> x; vector<double> xs; };

vector<vector<string>> parseCSV(const string& path){
    ifstream in(path); string content((istreambuf_iterator<char>(in)), istreambuf_iterator<char>());
    vector<vector<string>> rows; vector<string> row; string field; bool inq=false;
    for(size_t i=0;i<content.size();++i){
        char c=content[i];
        if(inq){
            if(c=='"'){
                if(i+1<content.size() && content[i+1]=='"'){ field.push_back('"'); ++i; }
                else inq=false;
            } else field.push_back(c);
        } else if(c=='"'){ inq=true; }
        else if(c==','){ row.push_back(field); field.clear(); }
        else if(c=='\r'){ /* ignore */ }
        else if(c=='\n'){ row.push_back(field); field.clear(); rows.push_back(row); row.clear(); }
        else field.push_back(c);
    }
    if(!field.empty() || !row.empty()){ row.push_back(field); rows.push_back(row); }
    // remove possible trailing empty row
    while(!rows.empty() && rows.back().empty()) rows.pop_back();
    return rows;
}

double euclid(const vector<double>& a, const vector<double>& b){
    double s=0; for(int k=0;k<D;++k){ double d=a[k]-b[k]; s+=d*d; } return sqrt(s);
}

vector<int> findWinner(const vector<vector<double>>& proto, const vector<double>& x){
    vector<pair<double,int>> ord;
    for(int i=0;i<NODES;++i) ord.push_back({euclid(proto[i], x), i});
    sort(ord.begin(), ord.end(), [](auto& a, auto& b){ if(a.first!=b.first) return a.first<b.first; return a.second<b.second; });
    vector<int> res; for(auto &p: ord) res.push_back(p.second);
    return res;
}

vector<vector<double>> trainSOM(const vector<Rec>& data, const vector<int>& idx){
    int n=idx.size();
    vector<vector<double>> proto(NODES, vector<double>(D));
    for(int i=0;i<NODES;++i) proto[i]=data[idx[(size_t)(i*n/NODES)]].xs;
    for(int t=0;t<50;++t){
        double s=2.5 - 2.0*t/49.0;
        vector<int> winners(n);
        for(int j=0;j<n;++j) winners[j]=findWinner(proto, data[idx[j]].xs)[0];
        vector<vector<double>> newproto(NODES, vector<double>(D,0.0));
        vector<double> wsum(NODES,0.0);
        for(int i=0;i<NODES;++i){
            int ri=i/GRID, ci=i%GRID;
            for(int j=0;j<n;++j){
                int w=winners[j]; int rw=w/GRID, cw=w%GRID;
                double dr=ri-rw, dc=ci-cw; double d2=dr*dr+dc*dc;
                double wgt=exp(-d2/(2*s*s));
                wsum[i]+=wgt;
                for(int k=0;k<D;++k) newproto[i][k]+=wgt*data[idx[j]].xs[k];
            }
            if(wsum[i]!=0) for(int k=0;k<D;++k) newproto[i][k]/=wsum[i];
        }
        proto=newproto;
    }
    return proto;
}

int mostFrequentTask(const vector<int>& tasks){
    if(tasks.empty()) return -1;
    map<int,int> cnt; for(int t: tasks) cnt[t]++;
    int best=-1, bc=-1;
    for(auto &kv: cnt){ if(kv.second>bc){ bc=kv.second; best=kv.first; } } // map ascending, first wins tie
    return best;
}

int main(){
    auto rows=parseCSV("movement.csv");
    vector<Rec> data;
    for(size_t r=1;r<rows.size();++r){
        if(rows[r].size()<29) continue;
        Rec rec; rec.child=rows[r][0]; rec.task=stoi(rows[r][1]); rec.x.resize(D);
        for(int k=0;k<D;++k) rec.x[k]=stod(rows[r][2+k]);
        data.push_back(rec);
    }
    // scaling per child
    map<string, vector<int>> byChild;
    for(int i=0;i<(int)data.size();++i) byChild[data[i].child].push_back(i);
    for(auto &kv: byChild){
        auto &ids=kv.second;
        for(int k=0;k<D;++k){
            double mean=0; for(int id: ids) mean+=data[id].x[k]; mean/=ids.size();
            double var=0; for(int id: ids){ double d=data[id].x[k]-mean; var+=d*d; }
            double sd = ids.size()>1 ? sqrt(var/(ids.size()-1)) : 0.0;
            for(int id: ids) data[id].xs.push_back(sd==0?0.0:(data[id].x[k]-mean)/sd);
        }
    }
    // Part1
    vector<int> allIdx; for(int i=0;i<(int)data.size();++i) allIdx.push_back(i);
    auto proto=trainSOM(data, allIdx);
    double qsum=0; int topoBad=0; vector<int> winCount(NODES,0);
    for(int id: allIdx){
        auto ord=findWinner(proto, data[id].xs);
        qsum+=euclid(proto[ord[0]], data[id].xs);
        winCount[ord[0]]++;
        int a=ord[0], b=ord[1];
        int dr=abs(a/GRID-b/GRID), dc=abs(a%GRID-b%GRID);
        bool neigh = (dr<=1 && dc<=1 && !(dr==0 && dc==0));
        if(!neigh) topoBad++;
    }
    double quant=qsum/allIdx.size();
    double topo=(double)topoBad/allIdx.size();
    int empty=0; for(int c: winCount) if(c==0) empty++;

    // Part2
    vector<string> names; for(auto &kv: byChild) names.push_back(kv.first);
    sort(names.begin(), names.end());
    map<string,int> childNum; for(int i=0;i<(int)names.size();++i) childNum[names[i]]=i;
    int rightNode=0, rightGroup=0;
    for(int fold=0; fold<9; ++fold){
        vector<int> trainIdx, testIdx;
        for(int i=0;i<(int)data.size();++i){
            if(childNum[data[i].child]%9==fold) testIdx.push_back(i);
            else trainIdx.push_back(i);
        }
        auto p=trainSOM(data, trainIdx);
        // training winners
        vector<int> trainWin(trainIdx.size());
        vector<vector<int>> nodeTasks(NODES);
        for(size_t j=0;j<trainIdx.size();++j){
            int w=findWinner(p, data[trainIdx[j]].xs)[0];
            trainWin[j]=w; nodeTasks[w].push_back(data[trainIdx[j]].task);
        }
        vector<int> nodeTask(NODES,-1);
        for(int i=0;i<NODES;++i) nodeTask[i]=mostFrequentTask(nodeTasks[i]);
        // hierarchical clustering to 7 groups
        struct Group{ vector<int> members; };
        vector<Group> groups; for(int i=0;i<NODES;++i) groups.push_back(Group{{i}});
        auto avgDist=[&](const Group& A, const Group& B)->double{
            double s=0; for(int a: A.members) for(int b: B.members) s+=euclid(p[a], p[b]);
            return s/((double)A.members.size()*B.members.size());
        };
        while(groups.size()>7){
            double bestD=1e100; int bi=-1,bj=-1; pair<int,int> bestKey={INT_MAX,INT_MAX};
            for(int i=0;i<(int)groups.size();++i) for(int j=i+1;j<(int)groups.size();++j){
                int mi=*min_element(groups[i].members.begin(), groups[i].members.end());
                int mj=*min_element(groups[j].members.begin(), groups[j].members.end());
                pair<int,int> key = mi<mj ? make_pair(mi,mj) : make_pair(mj,mi);
                double d=avgDist(groups[i], groups[j]);
                if(d<bestD-1e-12 || (fabs(d-bestD)<=1e-12 && key<bestKey)){
                    bestD=d; bi=i; bj=j; bestKey=key;
                }
            }
            // merge bj into bi
            groups[bi].members.insert(groups[bi].members.end(), groups[bj].members.begin(), groups[bj].members.end());
            groups.erase(groups.begin()+bj);
        }
        vector<int> nodeToGroup(NODES,-1);
        for(int g=0;g<(int)groups.size();++g) for(int n: groups[g].members) nodeToGroup[n]=g;
        vector<vector<int>> groupTasks(groups.size());
        for(size_t j=0;j<trainIdx.size();++j) groupTasks[nodeToGroup[trainWin[j]]].push_back(data[trainIdx[j]].task);
        vector<int> groupTask(groups.size(),-1);
        for(int g=0;g<(int)groups.size();++g) groupTask[g]=mostFrequentTask(groupTasks[g]);
        for(int id: testIdx){
            int w=findWinner(p, data[id].xs)[0];
            if(nodeTask[w]==data[id].task) rightNode++;
            int g=nodeToGroup[w];
            if(groupTask[g]==data[id].task) rightGroup++;
        }
    }
    ofstream out("results.json");
    out<<"{\n";
    out<<"  \"quantization_error\": "<<setprecision(17)<<quant<<"\n";
    out<<"  \"topographic_error\": "<<setprecision(17)<<topo<<"\n";
    out<<"  \"empty_nodes\": "<<empty<<"\n";
    out<<"  \"right_by_node\": "<<rightNode<<"\n";
    out<<"  \"right_by_group\": "<<rightGroup<<"\n";
    out<<"}\n";
    cerr<<"quant="<<quant<<" topo="<<topo<<" empty="<<empty<<" rightNode="<<rightNode<<" rightGroup="<<rightGroup<<"\n";
    return 0;
}
