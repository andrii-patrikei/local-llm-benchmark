#include <bits/stdc++.h>
using namespace std;

struct Row {
    string child;
    int task;
    array<long double,27> x;
};

// RFC 4180 parser: read whole file, parse fields separated by ',',
// quoted fields with "" escape, newline terminates record.
vector<vector<string>> parse_csv(const string &s) {
    vector<vector<string>> rows;
    vector<string> cur;
    string field;
    bool inq = false;
    bool field_quoted = false; // not strictly needed
    size_t i = 0;
    while (i < s.size()) {
        char c = s[i];
        if (inq) {
            if (c == '"') {
                if (i+1 < s.size() && s[i+1]=='"') { field += '"'; i += 2; }
                else { inq = false; i++; }
            } else { field += c; i++; }
        } else {
            if (c == '"') {
                // quote at start of field (or after? treat as entering quotes)
                inq = true; i++;
            } else if (c == ',') {
                cur.push_back(field); field.clear(); i++;
            } else if (c == '\r') {
                // CRLF or CR
                if (i+1 < s.size() && s[i+1]=='\n') i++;
                cur.push_back(field); field.clear();
                rows.push_back(cur); cur.clear();
                i++;
            } else if (c == '\n') {
                cur.push_back(field); field.clear();
                rows.push_back(cur); cur.clear();
                i++;
            } else { field += c; i++; }
        }
    }
    if (!field.empty() || !cur.empty()) {
        cur.push_back(field);
        rows.push_back(cur);
    }
    return rows;
}

array<long double,27> scale_vec(const array<long double,27>& x,
                                const array<long double,27>& mean,
                                const array<long double,27>& sd) {
    array<long double,27> out;
    for (int j=0;j<27;j++) out[j] = (sd[j]==0 ? 0.0L : (x[j]-mean[j])/sd[j]);
    return out;
}

void mean_sd(const vector<array<long double,27>>& vals,
             array<long double,27>& mean, array<long double,27>& sd) {
    int n = vals.size();
    for (int j=0;j<27;j++) {
        long double m = 0;
        for (auto &v: vals) m += v[j];
        m /= n;
        mean[j]=m;
        if (n>1) {
            long double var=0;
            for (auto &v: vals) var += (v[j]-m)*(v[j]-m);
            var /= (n-1);
            sd[j] = sqrt(var);
        } else sd[j]=0;
    }
}

int predict(const array<long double,27>& v,
            const array<array<long double,27>,7>& taskMean) {
    int bestTask = 1; long double bestDist = -1;
    for (int t=0;t<7;t++) {
        long double d=0;
        for (int j=0;j<27;j++) { long double diff=v[j]-taskMean[t][j]; d += diff*diff; }
        if (bestDist < 0 || d < bestDist) { bestDist=d; bestTask=t+1; }
    }
    return bestTask;
}

int main(){
    ios::sync_with_stdio(false);
    // read file
    ifstream in("movement.csv", ios::binary);
    if(!in){ cerr<<"cannot open movement.csv\n"; return 1; }
    string content((istreambuf_iterator<char>(in)), istreambuf_iterator<char>());
    auto rows = parse_csv(content);
    if(rows.empty()) return 1;
    vector<Row> recs;
    for(size_t r=1;r<rows.size();r++){
        if(rows[r].size()!=29) { cerr<<"bad row "<<r<<" size "<<rows[r].size()<<"\n"; return 1; }
        Row row; row.child=rows[r][0]; row.task=stoi(rows[r][1]);
        for(int j=0;j<27;j++) row.x[j]=stold(rows[r][2+j]);
        recs.push_back(row);
    }
    // sorted children
    vector<string> children;
    {
        set<string> s; for(auto &r: recs) s.insert(r.child);
        children.assign(s.begin(), s.end());
    }
    int C = children.size();
    unordered_map<string,int> idx;
    for(int i=0;i<C;i++) idx[children[i]]=i;
    // per child records
    vector<vector<Row>> byChild(C);
    for(auto &r: recs) byChild[idx[r.child]].push_back(r);
    for(int i=0;i<C;i++) if(byChild[i].size()!=8){ cerr<<"child "<<children[i]<<" has "<<byChild[i].size()<<"\n"; return 1; }

    // Per fold precompute task means (own and common)
    // ownTaskMean[fold][task]
    array<array<array<long double,27>,7>,9> ownMean;
    array<array<array<long double,27>,7>,9> commonMean;
    for(int f=0;f<9;f++){
        // own
        array<array<long double,27>,7> sum{};
        array<int,7> cnt{};
        for(auto &a: sum) a.fill(0);
        for(int ci=0;ci<C;ci++){
            if(ci%9==f) continue;
            vector<array<long double,27>> vals;
            for(auto &r: byChild[ci]) vals.push_back(r.x);
            array<long double,27> m, sd; mean_sd(vals,m,sd);
            for(auto &r: byChild[ci]){
                auto sc = scale_vec(r.x,m,sd);
                int t=r.task-1;
                for(int j=0;j<27;j++) sum[t][j]+=sc[j];
                cnt[t]++;
            }
        }
        for(int t=0;t<7;t++) for(int j=0;j<27;j++) ownMean[f][t][j]= sum[t][j]/cnt[t];
        // common
        vector<array<long double,27>> all;
        for(int ci=0;ci<C;ci++) if(ci%9!=f) for(auto &r: byChild[ci]) all.push_back(r.x);
        array<long double,27> m, sd; mean_sd(all,m,sd);
        array<array<long double,27>,7> sum2{}; array<int,7> cnt2{};
        for(auto &a: sum2) a.fill(0);
        for(int ci=0;ci<C;ci++) if(ci%9!=f) for(auto &r: byChild[ci]){
            auto sc=scale_vec(r.x,m,sd);
            int t=r.task-1;
            for(int j=0;j<27;j++) sum2[t][j]+=sc[j];
            cnt2[t]++;
        }
        for(int t=0;t<7;t++) for(int j=0;j<27;j++) commonMean[f][t][j]= sum2[t][j]/cnt2[t];
        // store global mean/sd for fold for test scaling in common evaluation:
        // save in separate arrays
        // We'll recompute below if needed; instead store in static arrays via lambda? Use file-scope via vectors:
        // Simpler: recompute in common loop.
        (void)m; (void)sd;
    }

    // Common share
    long long commonCorrect=0, commonTotal=0;
    for(int f=0;f<9;f++){
        vector<array<long double,27>> all;
        for(int ci=0;ci<C;ci++) if(ci%9!=f) for(auto &r: byChild[ci]) all.push_back(r.x);
        array<long double,27> m, sd; mean_sd(all,m,sd);
        for(int ci=0;ci<C;ci++) if(ci%9==f){
            for(auto &r: byChild[ci]){
                auto sc=scale_vec(r.x,m,sd);
                int p=predict(sc, commonMean[f]);
                if(p==r.task) commonCorrect++;
                commonTotal++;
            }
        }
    }
    double share_common = (double)commonCorrect/(double)commonTotal;

    // Own shares k=2..8
    array<long long,9> correct{}; array<long long,9> total{};
    correct.fill(0); total.fill(0);
    for(int ci=0;ci<C;ci++){
        int f=ci%9;
        // enumerate subsets by mask 1..255
        for(int mask=1; mask<256; ++mask){
            int k = __builtin_popcount((unsigned)mask);
            if(k<2) continue;
            vector<array<long double,27>> vals;
            vector<Row> subset;
            for(int i=0;i<8;i++) if(mask>>i &1){ vals.push_back(byChild[ci][i].x); subset.push_back(byChild[ci][i]); }
            array<long double,27> m, sd; mean_sd(vals,m,sd);
            for(auto &r: subset){
                auto sc=scale_vec(r.x,m,sd);
                int p=predict(sc, ownMean[f]);
                if(p==r.task) correct[k]++;
                total[k]++;
            }
        }
    }
    vector<double> share_own;
    for(int k=2;k<=8;k++) share_own.push_back((double)correct[k]/(double)total[k]);

    int enough = -1;
    for(int k=2;k<=8;k++){
        bool ok=true;
        for(int kk=k;kk<=8;kk++) if(!(share_own[kk-2] > share_common)) ok=false;
        if(ok){ enough=k; break; }
    }

    ofstream out("results.json");
    out.setf(ios::fixed); out<<setprecision(17);
    out<<"{\n  \"share_own\": [";
    for(int i=0;i<7;i++){ if(i) out<<", "; out<<share_own[i]; }
    out<<"],\n  \"share_common\": "<<share_common<<",\n  \"enough\": "<<enough<<",\n  \"right_with_3\": "<<correct[3]<<"\n}\n";
    // diagnostic to stderr
    cerr<<"common "<<commonCorrect<<"/"<<commonTotal<<" = "<<share_common<<"\n";
    for(int k=2;k<=8;k++) cerr<<"k="<<k<<" "<<correct[k]<<"/"<<total[k]<<" = "<<(double)correct[k]/(double)total[k]<<"\n";
    cerr<<"enough="<<enough<<"\n";
    return 0;
}
