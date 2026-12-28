#include <bits/stdc++.h>
using namespace std;

vector<vector<string>> parse_csv(const string& path){
    ifstream in(path, ios::binary);
    string content((istreambuf_iterator<char>(in)), istreambuf_iterator<char>());
    vector<vector<string>> rows;
    vector<string> row;
    string field;
    bool in_quotes=false;
    bool field_quoted=false;
    bool row_started=false;
    auto flush_field=[&](){ row.push_back(field); field.clear(); field_quoted=false; };
    auto flush_row=[&](){ flush_field(); rows.push_back(row); row.clear(); row_started=false; };
    for(size_t i=0;i<content.size();++i){
        char c=content[i];
        if(in_quotes){
            if(c=='"'){
                if(i+1<content.size() && content[i+1]=='"'){ field.push_back('"'); ++i; }
                else in_quotes=false;
            } else field.push_back(c);
        } else {
            if(c=='"' && field.empty() && !field_quoted){ in_quotes=true; field_quoted=true; row_started=true; }
            else if(c==','){ flush_field(); row_started=true; }
            else if(c=='\r'){ /* handle CRLF: ignore, next \n flush */ }
            else if(c=='\n'){ if(row_started || !row.empty() || !field.empty()) flush_row(); }
            else { field.push_back(c); row_started=true; }
        }
    }
    if(row_started || !row.empty() || !field.empty()) flush_row();
    return rows;
}

int main(){
    auto rows = parse_csv("movement.csv");
    if(rows.empty()){ cerr<<"empty\n"; return 1; }
    // header: child, task, 27 features => 29 columns
    int F = (int)rows[0].size()-2;
    struct Rec{ string child; int task; vector<double> x; };
    vector<Rec> recs;
    for(size_t r=1;r<rows.size();++r){
        if(rows[r].size() < 2+(size_t)F){ cerr<<"bad row "<<r<<" cols "<<rows[r].size()<<"\n"; return 1; }
        Rec rec; rec.child=rows[r][0]; rec.task=stoi(rows[r][1]);
        rec.x.resize(F);
        for(int j=0;j<F;++j) rec.x[j]=stod(rows[r][2+j]);
        recs.push_back(rec);
    }
    // sorted unique children
    vector<string> children;
    {
        set<string> s; for(auto &r:recs) s.insert(r.child);
        children.assign(s.begin(), s.end());
    }
    int C = children.size();
    unordered_map<string,int> child_idx;
    for(int i=0;i<C;++i) child_idx[children[i]]=i;
    // sanity
    cerr<<"children="<<C<<" recs="<<recs.size()<<" F="<<F<<"\n";

    // own-scaled matrix
    vector<vector<double>> own(recs.size(), vector<double>(F));
    {
        vector<vector<int>> idx_by_child(C);
        for(int i=0;i<(int)recs.size();++i) idx_by_child[child_idx[recs[i].child]].push_back(i);
        for(int c=0;c<C;++c){
            auto &idx=idx_by_child[c];
            for(int f=0;f<F;++f){
                double mean=0; for(int id: idx) mean+=recs[id].x[f]; mean/=idx.size();
                double var=0; for(int id: idx){ double d=recs[id].x[f]-mean; var+=d*d; }
                double sd = idx.size()>1 ? sqrt(var/(idx.size()-1)) : 0.0;
                for(int id: idx){
                    own[id][f] = (sd==0.0 ? 0.0 : (recs[id].x[f]-mean)/sd);
                }
            }
        }
    }

    auto predict = [&](const vector<double>& scaled, const vector<int>& train_ids,
                       const vector<vector<double>>& proto)->int{
        // proto[task-1]
        int best_task=1; double best_dist=1e300;
        for(int t=0;t<7;++t){
            double dist=0;
            for(int f=0;f<F;++f){ double d=scaled[f]-proto[t][f]; dist+=d*d; }
            if(dist < best_dist - 0){ best_dist=dist; best_task=t+1; } // strict, ascending => tie keeps smaller
            // Note: exact equality handled by strict <
        }
        return best_task;
    };

    vector<int> correct_common_per_child(C,0), correct_own_per_child(C,0);
    long long right_common=0, right_own=0;
    long long confusion[8][8]={};
    vector<double> common_scaled(F); // reuse per test

    for(int fold=0; fold<9; ++fold){
        vector<int> train_ids, test_ids;
        for(int i=0;i<(int)recs.size();++i){
            int ci=child_idx[recs[i].child];
            if(ci % 9 == fold) test_ids.push_back(i); else train_ids.push_back(i);
        }
        // common scale stats from training
        vector<double> mean(F,0), sd(F,0);
        for(int f=0;f<F;++f){
            double m=0; for(int id: train_ids) m+=recs[id].x[f]; m/=train_ids.size();
            double var=0; for(int id: train_ids){ double d=recs[id].x[f]-m; var+=d*d; }
            mean[f]=m; sd[f]= sqrt(var/(train_ids.size()-1));
        }
        // prototypes common: mean of scaled training per task
        vector<vector<double>> proto_common(7, vector<double>(F,0));
        vector<int> cnt_common(7,0);
        vector<vector<double>> scaled_train_common(train_ids.size(), vector<double>(F));
        for(size_t k=0;k<train_ids.size();++k){
            int id=train_ids[k];
            for(int f=0;f<F;++f) scaled_train_common[k][f]=(sd[f]==0?0.0:(recs[id].x[f]-mean[f])/sd[f]);
            int t=recs[id].task-1;
            for(int f=0;f<F;++f) proto_common[t][f]+=scaled_train_common[k][f];
            cnt_common[t]++;
        }
        for(int t=0;t<7;++t) for(int f=0;f<F;++f) proto_common[t][f]/=cnt_common[t];

        // prototypes own
        vector<vector<double>> proto_own(7, vector<double>(F,0));
        vector<int> cnt_own(7,0);
        for(int id: train_ids){
            int t=recs[id].task-1;
            for(int f=0;f<F;++f) proto_own[t][f]+=own[id][f];
            cnt_own[t]++;
        }
        for(int t=0;t<7;++t) for(int f=0;f<F;++f) proto_own[t][f]/=cnt_own[t];

        for(int id: test_ids){
            // common
            vector<double> sc(F);
            for(int f=0;f<F;++f) sc[f]=(sd[f]==0?0.0:(recs[id].x[f]-mean[f])/sd[f]);
            int pred_c = predict(sc, train_ids, proto_common);
            if(pred_c==recs[id].task){ right_common++; correct_common_per_child[child_idx[recs[id].child]]++; }
            confusion[recs[id].task][pred_c]++;

            // own
            int pred_o = predict(own[id], train_ids, proto_own);
            if(pred_o==recs[id].task){ right_own++; correct_own_per_child[child_idx[recs[id].child]]++; }
        }
    }

    long long better=0, worse=0;
    for(int c=0;c<C;++c){
        if(correct_own_per_child[c] > correct_common_per_child[c]) better++;
        else if(correct_own_per_child[c] < correct_common_per_child[c]) worse++;
    }
    // mixed_up
    int best_a=1,best_b=2; long long best_count=-1;
    for(int a=1;a<=7;++a) for(int b=a+1;b<=7;++b){
        long long cnt = confusion[a][b] + confusion[b][a];
        if(cnt > best_count){ best_count=cnt; best_a=a; best_b=b; }
        // ties: ascending iteration keeps earlier (smaller first, then smaller second)
    }
    cerr<<"right_common="<<right_common<<" right_own="<<right_own<<" better="<<better<<" worse="<<worse<<"\n";
    cerr<<"mixed_up=["<<best_a<<","<<best_b<<","<<best_count<<"]\n";
    // debug per child
    for(int c=0;c<C;++c) cerr<<children[c]<<" common "<<correct_common_per_child[c]<<" own "<<correct_own_per_child[c]<<"\n";

    ofstream out("results.json");
    out<<"{\n";
    out<<"  \"right_common\": "<<right_common<<",\n";
    out<<"  \"right_own\": "<<right_own<<",\n";
    out<<"  \"children_better\": "<<better<<",\n";
    out<<"  \"children_worse\": "<<worse<<",\n";
    out<<"  \"mixed_up\": ["<<best_a<<", "<<best_b<<", "<<best_count<<"]\n";
    out<<"}\n";
    return 0;
}
