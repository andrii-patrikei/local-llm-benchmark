#include <bits/stdc++.h>
using namespace std;

struct Record {
    string child;
    int task;
    vector<double> x; // 27
};

vector<vector<string>> parseCSV(const string& s) {
    vector<vector<string>> rows;
    vector<string> row;
    string field;
    bool inQuotes = false;
    bool fieldStarted = false; // track ?
    size_t i = 0;
    auto pushField = [&]() { row.push_back(field); field.clear(); };
    while (i < s.size()) {
        char c = s[i];
        if (inQuotes) {
            if (c == '"') {
                if (i+1 < s.size() && s[i+1] == '"') { field.push_back('"'); i += 2; }
                else { inQuotes = false; i++; }
            } else { field.push_back(c); i++; }
        } else {
            if (c == '"') { inQuotes = true; i++; }
            else if (c == ',') { pushField(); i++; }
            else if (c == '\r') {
                // CRLF or CR
                pushField(); rows.push_back(row); row.clear();
                if (i+1 < s.size() && s[i+1] == '\n') i += 2; else i++;
            } else if (c == '\n') { pushField(); rows.push_back(row); row.clear(); i++; }
            else { field.push_back(c); i++; }
        }
    }
    // trailing: if last char not newline, need push
    // Detect if file ended without newline: push field and row if row not empty or field not empty
    // Simpler: if s not empty and last char != '\n' and != '\r', then push
    if (!s.empty() && s.back() != '\n' && s.back() != '\r') {
        pushField(); rows.push_back(row);
    }
    return rows;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    string content;
    {
        ifstream in("movement.csv", ios::binary);
        stringstream ss; ss << in.rdbuf(); content = ss.str();
    }
    auto rows = parseCSV(content);
    if (rows.empty()) return 1;
    // header rows[0]
    vector<Record> recs;
    for (size_t r = 1; r < rows.size(); ++r) {
        if (rows[r].size() != 29) {
            cerr << "bad row " << r << " size " << rows[r].size() << "\n";
            return 1;
        }
        Record rec;
        rec.child = rows[r][0];
        rec.task = stoi(rows[r][1]);
        rec.x.resize(27);
        for (int j=0;j<27;j++) rec.x[j] = stod(rows[r][2+j]);
        recs.push_back(rec);
    }
    // sorted child names lexicographic
    vector<string> children;
    {
        set<string> s;
        for (auto &r: recs) s.insert(r.child);
        children.assign(s.begin(), s.end());
    }
    sort(children.begin(), children.end()); // set already sorted
    int C = children.size(); // 54
    unordered_map<string,int> idx;
    for (int i=0;i<C;i++) idx[children[i]]=i;
    // records per child, preserving file order
    vector<vector<Record>> byChild(C);
    for (auto &r: recs) byChild[idx[r.child]].push_back(r);
    for (int i=0;i<C;i++) if (byChild[i].size()!=8) { cerr<<"child "<<children[i]<<" count "<<byChild[i].size()<<"\n"; return 1; }

    auto mean_sd = [&](const vector<vector<double>>& mat, vector<double>& mean, vector<double>& sd) {
        int n = mat.size();
        mean.assign(27,0); sd.assign(27,0);
        for (int j=0;j<27;j++) {
            double sum=0; for (auto &v: mat) sum+=v[j];
            mean[j]=sum/n;
            if (n>1) {
                double ss=0; for (auto &v: mat) { double d=v[j]-mean[j]; ss+=d*d; }
                sd[j]=sqrt(ss/(n-1));
            } else sd[j]=0;
        }
    };
    auto scale_mat = [&](const vector<vector<double>>& mat, const vector<double>& mean, const vector<double>& sd) {
        vector<vector<double>> out = mat;
        for (auto &v: out) for (int j=0;j<27;j++) v[j] = (sd[j]==0? 0.0 : (v[j]-mean[j])/sd[j]);
        return out;
    };
    auto build_prototypes = [&](const vector<vector<double>>& scaledTrain, const vector<int>& tasks) {
        // prototype[task 1..7][27]
        vector<vector<double>> proto(8, vector<double>(27,0));
        vector<int> cnt(8,0);
        for (size_t i=0;i<scaledTrain.size();i++) {
            int t=tasks[i];
            for (int j=0;j<27;j++) proto[t][j]+=scaledTrain[i][j];
            cnt[t]++;
        }
        for (int t=1;t<=7;t++) if (cnt[t]>0) for (int j=0;j<27;j++) proto[t][j]/=cnt[t];
        return proto;
    };
    auto classify = [&](const vector<double>& v, const vector<vector<double>>& proto) {
        int best=1; double bestDist = numeric_limits<double>::infinity();
        for (int t=1;t<=7;t++) {
            double d=0; for (int j=0;j<27;j++) { double diff=v[j]-proto[t][j]; d+=diff*diff; }
            if (d < bestDist) { bestDist=d; best=t; } // strict < keeps smaller on tie
        }
        return best;
    };

    long long rightOwn[9] = {}; // index k=2..8 -> 0..6
    long long totalOwn[9] = {};
    long long rightCommon = 0;
    long long totalCommon = 0;

    for (int fold=0; fold<9; ++fold) {
        vector<int> trainIdx, testIdx;
        for (int i=0;i<C;i++) if (i%9==fold) testIdx.push_back(i); else trainIdx.push_back(i);

        // --- Own scale prototypes ---
        vector<vector<double>> scaledTrain;
        vector<int> trainTasks;
        for (int ci: trainIdx) {
            vector<vector<double>> mat;
            for (auto &r: byChild[ci]) { mat.push_back(r.x); trainTasks.push_back(r.task); }
            vector<double> mean, sd;
            mean_sd(mat, mean, sd);
            auto sc = scale_mat(mat, mean, sd);
            for (auto &v: sc) scaledTrain.push_back(v);
        }
        auto protoOwn = build_prototypes(scaledTrain, trainTasks);

        // test children own
        for (int ci: testIdx) {
            auto &childRecs = byChild[ci];
            for (int mask=1; mask<256; ++mask) {
                int k = __builtin_popcount((unsigned)mask);
                if (k<2) continue;
                vector<vector<double>> mat;
                vector<int> tasks;
                for (int b=0;b<8;b++) if (mask>>b &1) { mat.push_back(childRecs[b].x); tasks.push_back(childRecs[b].task); }
                vector<double> mean, sd;
                mean_sd(mat, mean, sd);
                auto sc = scale_mat(mat, mean, sd);
                for (size_t i=0;i<sc.size();i++) {
                    int pred = classify(sc[i], protoOwn);
                    totalOwn[k-2]++;
                    if (pred==tasks[i]) rightOwn[k-2]++;
                }
            }
        }

        // --- Common scale ---
        vector<vector<double>> trainMat;
        vector<int> trainTasks2;
        for (int ci: trainIdx) for (auto &r: byChild[ci]) { trainMat.push_back(r.x); trainTasks2.push_back(r.task); }
        vector<double> meanC, sdC;
        mean_sd(trainMat, meanC, sdC);
        auto scaledTrainC = scale_mat(trainMat, meanC, sdC);
        auto protoCommon = build_prototypes(scaledTrainC, trainTasks2);
        for (int ci: testIdx) {
            vector<vector<double>> mat; vector<int> tasks;
            for (auto &r: byChild[ci]) { mat.push_back(r.x); tasks.push_back(r.task); }
            auto sc = scale_mat(mat, meanC, sdC);
            for (size_t i=0;i<sc.size();i++) {
                int pred = classify(sc[i], protoCommon);
                totalCommon++;
                if (pred==tasks[i]) rightCommon++;
            }
        }
    }

    vector<double> share_own;
    for (int k=2;k<=8;k++) share_own.push_back((double)rightOwn[k-2]/(double)totalOwn[k-2]);
    double share_common = (double)rightCommon/(double)totalCommon;
    int enough = -1;
    for (int k=2;k<=8;k++) {
        bool ok=true;
        for (int kk=k; kk<=8; ++kk) if (!(share_own[kk-2] > share_common)) ok=false;
        if (ok) { enough=k; break; }
    }
    // output results.json with full precision (17 significant digits)
    ofstream out("results.json");
    out << "{\n";
    out << "\"share_own\": [";
    for (int i=0;i<7;i++) {
        if (i) out << ", ";
        out << std::setprecision(17) << share_own[i]; // ??? fixed may produce many digits but okay? Better use max_digits10 non-fixed
        // Actually redo: we already printed; keep.
    }
    out << "],\n";
    // We printed fixed above - acceptable but let's instead rewrite? Keep fixed 17 decimal places.
    out << "\"share_common\": " << std::setprecision(17) << share_common << ",\n";
    out << "\"enough\": " << enough << ",\n";
    out << "\"right_with_3\": " << rightOwn[1] << "\n";
    out << "}\n";
    cerr << "share_own:";
    for (auto v: share_own) cerr << " " << v;
    cerr << "\nshare_common " << share_common << " enough " << enough << " right3 " << rightOwn[1] << " totalCommon " << totalCommon << "\n";
    return 0;
}
