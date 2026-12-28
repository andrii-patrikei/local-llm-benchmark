#include <bits/stdc++.h>
using namespace std;

vector<vector<string>> parseCSV(const string& path){
    ifstream in(path, ios::binary);
    string data((istreambuf_iterator<char>(in)), istreambuf_iterator<char>());
    vector<vector<string>> rows;
    vector<string> row;
    string field;
    bool inQuotes=false;
    bool fieldStarted=false;
    for(size_t i=0;i<data.size();++i){
        char c=data[i];
        if(inQuotes){
            if(c=='"'){
                if(i+1<data.size() && data[i+1]=='"'){ field.push_back('"'); ++i; }
                else inQuotes=false;
            } else field.push_back(c);
        } else if(c=='"' && field.empty() && !fieldStarted){
            inQuotes=true; fieldStarted=true;
        } else if(c==','){
            row.push_back(field); field.clear(); fieldStarted=false;
        } else if(c=='\r'){
            // handle CRLF
            if(i+1<data.size() && data[i+1]=='\n') ++i;
            row.push_back(field); field.clear(); fieldStarted=false;
            rows.push_back(row); row.clear();
        } else if(c=='\n'){
            row.push_back(field); field.clear(); fieldStarted=false;
            rows.push_back(row); row.clear();
        } else { field.push_back(c); fieldStarted=true; }
    }
    if(!field.empty() || !row.empty()){
        row.push_back(field); rows.push_back(row);
    }
    return rows;
}

struct Rec{
    int childIdx; // global sorted index
    int task; // 0..6
    vector<double> x; // scaled
};

int F=27, T=7;
vector<Rec> recs;
vector<string> childNames; // sorted
unordered_map<string,int> childToIdx;

int predictOne(const Rec& r, const array<array<double,27>,7>& centroids, const array<int,7>& counts, const vector<int>& feats){
    int bestTask=-1;
    double bestDist=1e100;
    for(int t=0;t<T;++t){
        if(counts[t]==0) continue;
        double d=0;
        for(int f: feats){
            double diff=r.x[f]-centroids[t][f];
            d+=diff*diff;
        }
        if(d < bestDist){ // strict: tie keeps smaller task
            bestDist=d; bestTask=t;
        }
    }
    return bestTask;
}

// centroids from list of child indices (global)
array<array<double,27>,7> computeCentroids(const vector<int>& trainChildIdx, const array<int,7>& countsOutDummy = {}) {
    // counts computed separately if needed; here return centroids only via global helper below
    return {};
}

struct Centroids{
    array<array<double,27>,7> c;
    array<int,7> cnt;
};

Centroids makeCentroids(const vector<int>& trainChildIdx){
    // build set for quick check
    vector<char> inTrain(100,0);
    for(int id: trainChildIdx) inTrain[id]=1;
    Centroids res;
    res.c.fill(array<double,27>{});
    res.cnt.fill(0);
    array<array<double,27>,7> sums{};
    for(auto &a: sums) a.fill(0.0);
    for(auto &r: recs){
        if(!inTrain[r.childIdx]) continue;
        res.cnt[r.task]++;
        for(int f=0;f<F;++f) sums[r.task][f]+=r.x[f];
    }
    for(int t=0;t<T;++t){
        if(res.cnt[t]>0) for(int f=0;f<F;++f) res.c[t][f]=sums[t][f]/res.cnt[t];
    }
    return res;
}

int evaluateSelection(const vector<int>& group, const vector<int>& feats){
    // group already sorted by name (ascending global idx)
    int n=group.size();
    vector<int> part(n);
    for(int j=0;j<n;++j) part[j]=j%8;
    int correct=0;
    // For each part, train = group except that part
    for(int p=0;p<8;++p){
        vector<int> train;
        train.reserve(n);
        for(int j=0;j<n;++j) if(part[j]!=p) train.push_back(group[j]);
        Centroids cen=makeCentroids(train);
        // test recordings whose child is in this part
        vector<char> isTest(100,0);
        for(int j=0;j<n;++j) if(part[j]==p) isTest[group[j]]=1;
        for(auto &r: recs){
            if(!isTest[r.childIdx]) continue;
            int pred=predictOne(r, cen.c, cen.cnt, feats);
            if(pred==r.task) ++correct;
        }
    }
    return correct;
}

vector<int> greedySelect(const vector<int>& group){
    vector<int> chosen;
    vector<char> used(F,0);
    for(int iter=0; iter<5; ++iter){
        int bestScore=-1;
        int bestFeat=-1;
        for(int f=0; f<F; ++f){
            if(used[f]) continue;
            vector<int> cand=chosen; cand.push_back(f);
            int score=evaluateSelection(group, cand);
            if(score>bestScore){ bestScore=score; bestFeat=f; }
        }
        chosen.push_back(bestFeat);
        used[bestFeat]=1;
    }
    return chosen;
}

int evaluateFold(const vector<int>& trainChildren, const vector<int>& testChildren, const vector<int>& feats){
    Centroids cen=makeCentroids(trainChildren);
    vector<char> isTest(100,0);
    for(int id: testChildren) isTest[id]=1;
    int correct=0;
    for(auto &r: recs){
        if(!isTest[r.childIdx]) continue;
        int pred=predictOne(r, cen.c, cen.cnt, feats);
        if(pred==r.task) ++correct;
    }
    return correct;
}

int main(){
    auto rows=parseCSV("movement.csv");
    if(rows.empty()) return 1;
    // header is rows[0], data rows[1..]
    vector<vector<double>> raw; // per row
    vector<string> rawChild;
    vector<int> rawTask;
    for(size_t i=1;i<rows.size();++i){
        if(rows[i].size()<2+27) continue; // skip possible empty
        rawChild.push_back(rows[i][0]);
        rawTask.push_back(stoi(rows[i][1])-1);
        vector<double> v;
        for(int f=0;f<27;++f) v.push_back(stod(rows[i][2+f]));
        raw.push_back(v);
    }
    childNames = rawChild;
    sort(childNames.begin(), childNames.end());
    childNames.erase(unique(childNames.begin(), childNames.end()), childNames.end());
    for(int i=0;i<(int)childNames.size();++i) childToIdx[childNames[i]]=i;

    // scale per child
    recs.resize(raw.size());
    for(size_t i=0;i<raw.size();++i){
        recs[i].childIdx=childToIdx[rawChild[i]];
        recs[i].task=rawTask[i];
        recs[i].x.assign(27,0.0);
    }
    // group indices per child
    vector<vector<int>> idxByChild(childNames.size());
    for(size_t i=0;i<raw.size();++i) idxByChild[recs[i].childIdx].push_back((int)i);
    for(int cid=0; cid<(int)childNames.size(); ++cid){
        auto &idxs=idxByChild[cid];
        for(int f=0;f<F;++f){
            double mean=0;
            for(int id: idxs) mean+=raw[id][f];
            mean/=idxs.size();
            double var=0;
            for(int id: idxs){ double d=raw[id][f]-mean; var+=d*d; }
            if((int)idxs.size()>1) var/=((int)idxs.size()-1);
            double sd=sqrt(var);
            if(sd==0){
                for(int id: idxs) recs[id].x[f]=0.0;
            } else {
                for(int id: idxs) recs[id].x[f]=(raw[id][f]-mean)/sd;
            }
        }
    }

    // All children sorted 0..53
    vector<int> allChildren;
    for(int i=0;i<(int)childNames.size();++i) allChildren.push_back(i);

    vector<int> features_all=greedySelect(allChildren);

    // Honest
    int right_honest=0;
    vector<vector<int>> foldFeatures(9);
    for(int fold=0; fold<9; ++fold){
        vector<int> train, test;
        for(int i=0;i<(int)childNames.size();++i){
            if(i%9==fold) test.push_back(i); else train.push_back(i);
        }
        vector<int> feats=greedySelect(train);
        foldFeatures[fold]=feats;
        right_honest+=evaluateFold(train, test, feats);
    }

    // Convenient
    int right_convenient=0;
    for(int fold=0; fold<9; ++fold){
        vector<int> train, test;
        for(int i=0;i<(int)childNames.size();++i){
            if(i%9==fold) test.push_back(i); else train.push_back(i);
        }
        right_convenient+=evaluateFold(train, test, features_all);
    }

    // always chosen: intersection
    set<int> inter(foldFeatures[0].begin(), foldFeatures[0].end());
    for(int fold=1; fold<9; ++fold){
        set<int> s(foldFeatures[fold].begin(), foldFeatures[fold].end());
        set<int> nxt;
        for(int v: inter) if(s.count(v)) nxt.insert(v);
        inter=nxt;
    }
    int always_chosen=(int)inter.size();

    ofstream out("results.json");
    out<<"{\n";
    out<<"  \"right_honest\": "<<right_honest<<",\n";
    out<<"  \"right_convenient\": "<<right_convenient<<",\n";
    out<<"  \"features_all\": [";
    for(size_t i=0;i<features_all.size();++i){ if(i) out<<", "; out<<features_all[i]; }
    out<<"],\n";
    out<<"  \"features_fold_0\": [";
    for(size_t i=0;i<foldFeatures[0].size();++i){ if(i) out<<", "; out<<foldFeatures[0][i]; }
    out<<"],\n";
    out<<"  \"always_chosen\": "<<always_chosen<<"\n";
    out<<"}";
    return 0;
}
