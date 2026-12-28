#include <bits/stdc++.h>
using namespace std;

vector<vector<string>> parse_csv(const string& path){
    ifstream in(path);
    string all((istreambuf_iterator<char>(in)), istreambuf_iterator<char>());
    vector<vector<string>> rows;
    vector<string> row;
    string field;
    bool inq=false;
    for(size_t i=0;i<all.size();++i){
        char c=all[i];
        if(inq){
            if(c=='"'){
                if(i+1<all.size() && all[i+1]=='"'){ field.push_back('"'); ++i; }
                else inq=false;
            } else field.push_back(c);
        } else {
            if(c=='"') inq=true;
            else if(c==','){ row.push_back(field); field.clear(); }
            else if(c=='\r'){ /* ignore */ }
            else if(c=='\n'){ row.push_back(field); field.clear(); rows.push_back(row); row.clear(); }
            else field.push_back(c);
        }
    }
    if(!field.empty() || !row.empty()){ row.push_back(field); rows.push_back(row); }
    return rows;
}

struct Rec{
    string child;
    int task;
    vector<double> x; // scaled
    vector<double> raw;
};

vector<vector<double>> train_som(const vector<Rec>& data){
    int n=data.size();
    int F=data[0].x.size();
    vector<vector<double>> nodes(25, vector<double>(F));
    for(int i=0;i<25;++i){
        int idx = (int)(( (long long)i * n) / 25);
        nodes[i]=data[idx].x;
    }
    for(int t=0;t<50;++t){
        double s = 2.5 - 2.0*t/49.0;
        vector<int> winner(n);
        for(int k=0;k<n;++k){
            double best=1e300; int bi=0;
            for(int i=0;i<25;++i){
                double d2=0;
                for(int f=0;f<F;++f){ double diff=data[k].x[f]-nodes[i][f]; d2+=diff*diff; }
                double d=sqrt(d2);
                if(d<best-1e-15 || (d==best && i<bi)){ best=d; bi=i; }
                // tie handling: strict < keeps smaller i since iterate ascending; above condition redundant
                // Actually if d<best then update; if equal keep earlier.
            }
            // redo cleanly: above logic with -1e-15 could skip equal? Keep simple: recompute? No, loop already: first sets, subsequent d<best-1e-15 updates, equal not.
            // But need ensure bi set when first: best init large.
            winner[k]=bi;
        }
        // Actually winner determination above: need verify bi initialization. It works because first i updates.
        vector<vector<double>> new_nodes(25, vector<double>(F,0.0));
        vector<double> wsum(25,0.0);
        vector<vector<double>> w(n, vector<double>(25));
        for(int i=0;i<25;++i){
            double sumw=0;
            for(int k=0;k<n;++k){
                int wk=winner[k];
                int r_i=i/5, c_i=i%5, r_w=wk/5, c_w=wk%5;
                double dr=r_i-r_w, dc=c_i-c_w;
                double d2=dr*dr+dc*dc;
                double weight=exp(-d2/(2*s*s));
                w[k][i]=weight;
                sumw+=weight;
                for(int f=0;f<F;++f) new_nodes[i][f]+=weight*data[k].x[f];
            }
            for(int f=0;f<F;++f) new_nodes[i][f]/=sumw;
        }
        nodes=new_nodes;
    }
    return nodes;
}

int winner_of(const vector<double>& x, const vector<vector<double>>& nodes){
    double best=1e300; int bi=0;
    for(int i=0;i<25;++i){
        double d2=0; for(size_t f=0;f<x.size();++f){ double diff=x[f]-nodes[i][f]; d2+=diff*diff; }
        double d=sqrt(d2);
        if(d<best){ best=d; bi=i; }
    }
    return bi;
}
vector<int> sorted_nodes(const vector<double>& x, const vector<vector<double>>& nodes){
    vector<pair<double,int>> v;
    for(int i=0;i<25;++i){
        double d2=0; for(size_t f=0;f<x.size();++f){ double diff=x[f]-nodes[i][f]; d2+=diff*diff; }
        v.emplace_back(sqrt(d2), i);
    }
    sort(v.begin(), v.end(), [](auto &a, auto &b){
        if(a.first!=b.first) return a.first<b.first;
        return a.second<b.second;
    });
    vector<int> res; for(auto &p:v) res.push_back(p.second);
    return res;
}
bool neighbours(int a,int b){
    if(a==b) return false;
    int dr=abs(a/5-b/5), dc=abs(a%5-b%5);
    return max(dr,dc)==1;
}
int majority_task(const vector<int>& tasks){
    // tasks values 1..7, count
    int cnt[8]={0};
    for(int t: tasks) cnt[t]++;
    int best=1; for(int t=2;t<=7;++t) if(cnt[t]>cnt[best]) best=t;
    return best;
}

int main(){
    auto rows=parse_csv("movement.csv");
    // rows[0] header
    vector<Rec> recs;
    for(size_t r=1;r<rows.size();++r){
        if(rows[r].size()<29) continue;
        Rec rec;
        rec.child=rows[r][0];
        rec.task=stoi(rows[r][1]);
        for(int f=0;f<27;++f) rec.raw.push_back(stod(rows[r][2+f]));
        recs.push_back(rec);
    }
    // scaling per child: group by child (all 8)
    map<string, vector<int>> byChild;
    for(int i=0;i<(int)recs.size();++i) byChild[recs[i].child].push_back(i);
    for(auto &kv: byChild){
        auto &idx=kv.second;
        int m=idx.size();
        for(int f=0;f<27;++f){
            double mean=0; for(int id: idx) mean+=recs[id].raw[f];
            mean/=m;
            double var=0; for(int id: idx){ double d=recs[id].raw[f]-mean; var+=d*d; }
            double sd = m>1 ? sqrt(var/(m-1)) : 0;
            for(int id: idx){
                double v = (sd==0? 0.0 : (recs[id].raw[f]-mean)/sd);
                if(recs[id].x.size()<27) recs[id].x.assign(27,0);
                recs[id].x[f]=v;
            }
        }
    }
    // Part 1
    auto nodes1=train_som(recs);
    double qsum=0; int topBad=0;
    vector<int> win1(recs.size());
    vector<int> winCount(25,0);
    for(size_t k=0;k<recs.size();++k){
        auto order=sorted_nodes(recs[k].x, nodes1);
        win1[k]=order[0];
        winCount[order[0]]++;
        double d2=0; for(size_t f=0;f<recs[k].x.size();++f){ double diff=recs[k].x[f]-nodes1[order[0]][f]; d2+=diff*diff; }
        qsum+=sqrt(d2);
        if(!neighbours(order[0], order[1])) topBad++;
    }
    double quantization_error=qsum/recs.size();
    double topographic_error=(double)topBad/recs.size();
    int empty_nodes=0; for(int c: winCount) if(c==0) empty_nodes++;

    // Part 2
    vector<string> names;
    for(auto &kv: byChild) names.push_back(kv.first);
    sort(names.begin(), names.end());
    map<string,int> childNum;
    for(int i=0;i<(int)names.size();++i) childNum[names[i]]=i;
    long long right_by_node=0, right_by_group=0;
    for(int fold=0; fold<9; ++fold){
        vector<Rec> train, test;
        for(auto &r: recs){
            if(childNum[r.child]%9==fold) test.push_back(r);
            else train.push_back(r);
        }
        auto nodes=train_som(train);
        // by node
        vector<vector<int>> trainTasks(25);
        for(auto &r: train){
            int w=winner_of(r.x, nodes);
            trainTasks[w].push_back(r.task);
        }
        vector<int> nodeTask(25, -1);
        vector<char> nodeHas(25,0);
        for(int i=0;i<25;++i) if(!trainTasks[i].empty()){ nodeHas[i]=1; nodeTask[i]=majority_task(trainTasks[i]); }
        for(auto &r: test){
            int w=winner_of(r.x, nodes);
            if(nodeHas[w] && nodeTask[w]==r.task) right_by_node++;
        }
        // hierarchical grouping
        vector<vector<int>> groups;
        for(int i=0;i<25;++i) groups.push_back({i});
        while(groups.size()>7){
            double bestDist=1e300; int bestA=-1, bestB=-1; int bestMin1=100, bestMin2=100;
            for(int a=0;a<(int)groups.size();++a){
                for(int b=a+1;b<(int)groups.size();++b){
                    double sum=0; int cnt=0;
                    for(int u: groups[a]) for(int v: groups[b]){
                        double d2=0; for(size_t f=0;f<nodes[u].size();++f){ double diff=nodes[u][f]-nodes[v][f]; d2+=diff*diff; }
                        sum+=sqrt(d2); cnt++;
                    }
                    double avg=sum/cnt;
                    int min1=*min_element(groups[a].begin(), groups[a].end());
                    int min2=*min_element(groups[b].begin(), groups[b].end());
                    if(min1>min2) swap(min1,min2);
                    bool better=false;
                    if(avg<bestDist) better=true;
                    else if(avg==bestDist){
                        if(min1<bestMin1 || (min1==bestMin1 && min2<bestMin2)) better=true;
                    }
                    if(better){ bestDist=avg; bestA=a; bestB=b; bestMin1=min1; bestMin2=min2; }
                }
            }
            vector<int> merged=groups[bestA];
            merged.insert(merged.end(), groups[bestB].begin(), groups[bestB].end());
            vector<vector<int>> newGroups;
            for(int i=0;i<(int)groups.size();++i) if(i!=bestA && i!=bestB) newGroups.push_back(groups[i]);
            newGroups.push_back(merged);
            groups=newGroups;
        }
        // node -> group index
        vector<int> nodeGroup(25,-1);
        for(int gi=0; gi<(int)groups.size(); ++gi) for(int nd: groups[gi]) nodeGroup[nd]=gi;
        vector<vector<int>> groupTasks(groups.size());
        for(auto &r: train){
            int w=winner_of(r.x, nodes);
            groupTasks[nodeGroup[w]].push_back(r.task);
        }
        vector<int> groupTask(groups.size(), -1);
        vector<char> groupHas(groups.size(),0);
        for(size_t gi=0; gi<groups.size(); ++gi) if(!groupTasks[gi].empty()){ groupHas[gi]=1; groupTask[gi]=majority_task(groupTasks[gi]); }
        for(auto &r: test){
            int w=winner_of(r.x, nodes);
            int gi=nodeGroup[w];
            if(groupHas[gi] && groupTask[gi]==r.task) right_by_group++;
        }
    }
    ofstream out("results.json");
    out.setf(ios::fixed); out<<setprecision(17);
    // Need integers as ints, floats as numbers. Use manual formatting.
    out.unsetf(ios::floatfield);
    // Build string with high precision
    stringstream ss;
    ss<<"{\"quantization_error\": "<<setprecision(17)<<quantization_error
      <<", \"topographic_error\": "<<setprecision(17)<<topographic_error
      <<", \"empty_nodes\": "<<empty_nodes
      <<", \"right_by_node\": "<<right_by_node
      <<", \"right_by_group\": "<<right_by_group<<"}\n";
    // Actually out already opened; write ss
    out<<ss.str();
    return 0;
}
