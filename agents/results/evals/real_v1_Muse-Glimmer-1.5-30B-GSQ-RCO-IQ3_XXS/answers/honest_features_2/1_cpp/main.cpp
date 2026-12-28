#include <bits/stdc++.h>
using namespace std;

vector<vector<string>> parseCSV(const string& path) {
    ifstream in(path);
    string content((istreambuf_iterator<char>(in)), istreambuf_iterator<char>());
    vector<vector<string>> rows;
    vector<string> row;
    string field;
    bool inQuotes = false;
    for (size_t i = 0; i < content.size(); ++i) {
        char c = content[i];
        if (inQuotes) {
            if (c == '"') {
                if (i + 1 < content.size() && content[i+1] == '"') { field.push_back('"'); ++i; }
                else inQuotes = false;
            } else field.push_back(c);
        } else {
            if (c == '"') inQuotes = true;
            else if (c == ',') { row.push_back(field); field.clear(); }
            else if (c == '\r') { /* ignore */ }
            else if (c == '\n') { row.push_back(field); field.clear(); rows.push_back(row); row.clear(); }
            else field.push_back(c);
        }
    }
    if (!field.empty() || !row.empty()) { row.push_back(field); rows.push_back(row); }
    return rows;
}

struct Rec { string child; int task; vector<double> x; };

int main() {
    auto rows = parseCSV("movement.csv");
    if (rows.empty()) return 1;
    // header rows[0]
    vector<Rec> recs;
    for (size_t i = 1; i < rows.size(); ++i) {
        if (rows[i].size() < 29) continue;
        Rec r; r.child = rows[i][0]; r.task = stoi(rows[i][1]);
        r.x.resize(27);
        for (int f = 0; f < 27; ++f) r.x[f] = stod(rows[i][2+f]);
        recs.push_back(r);
    }
    // scaled
    vector<vector<double>> scaled(recs.size(), vector<double>(27, 0.0));
    map<string, vector<int>> byChild;
    for (int i = 0; i < (int)recs.size(); ++i) byChild[recs[i].child].push_back(i);
    for (auto &kv : byChild) {
        auto &idx = kv.second;
        for (int f = 0; f < 27; ++f) {
            double mean = 0;
            for (int id : idx) mean += recs[id].x[f];
            mean /= idx.size();
            double ss = 0;
            for (int id : idx) ss += (recs[id].x[f]-mean)*(recs[id].x[f]-mean);
            double sd = idx.size() > 1 ? sqrt(ss / (idx.size()-1)) : 0.0;
            if (sd == 0.0) {
                for (int id : idx) scaled[id][f] = 0.0;
            } else {
                for (int id : idx) scaled[id][f] = (recs[id].x[f]-mean)/sd;
            }
        }
    }

    auto recordsOfChildren = [&](const vector<string>& names)->vector<int>{
        vector<int> v;
        for (auto &n : names) for (int id : byChild[n]) v.push_back(id);
        return v;
    };

    // evaluate: train idx, test idx, chosen features
    function<int(const vector<int>&, const vector<int>&, const vector<int>&)> evaluate =
    [&](const vector<int>& train, const vector<int>& test, const vector<int>& chosen)->int{
        // centroids per task
        map<int, vector<double>> cent; map<int,int> cnt;
        for (int id : train) {
            if (cent.find(recs[id].task)==cent.end()) { cent[recs[id].task]=vector<double>(chosen.size(),0.0); cnt[recs[id].task]=0; }
            for (size_t k=0;k<chosen.size();++k) cent[recs[id].task][k] += scaled[id][chosen[k]];
            cnt[recs[id].task]++;
        }
        for (auto &kv : cent) for (double &v : kv.second) v /= cnt[kv.first];
        int correct = 0;
        for (int id : test) {
            double bestDist = 1e100; int bestTask = INT_MAX;
            // iterate tasks ascending for tie: use sorted keys
            vector<int> tasks;
            for (auto &kv : cent) tasks.push_back(kv.first);
            sort(tasks.begin(), tasks.end());
            for (int t : tasks) {
                double d = 0;
                for (size_t k=0;k<chosen.size();++k) { double diff = scaled[id][chosen[k]] - cent[t][k]; d += diff*diff; }
                if (d < bestDist) { bestDist = d; bestTask = t; } // strict: smaller task wins on tie because ascending
                // Note: if d == bestDist exactly, keep earlier (smaller)
            }
            if (bestTask == recs[id].task) ++correct;
        }
        return correct;
    };

    // greedy selection for a group (sorted names)
    function<vector<int>(const vector<string>&)> greedy = [&](const vector<string>& groupSorted)->vector<int>{
        // parts j mod 8
        vector<vector<string>> parts(8);
        for (int j = 0; j < (int)groupSorted.size(); ++j) parts[j % 8].push_back(groupSorted[j]);
        vector<vector<int>> partTrain(8), partTest(8);
        for (int p = 0; p < 8; ++p) {
            partTest[p] = recordsOfChildren(parts[p]);
            vector<string> others;
            for (int q = 0; q < 8; ++q) if (q != p) others.insert(others.end(), parts[q].begin(), parts[q].end());
            partTrain[p] = recordsOfChildren(others);
        }
        vector<int> chosen;
        vector<char> used(27, 0);
        for (int step = 0; step < 5; ++step) {
            int bestFeat = -1; int bestScore = -1;
            for (int f = 0; f < 27; ++f) if (!used[f]) {
                vector<int> cand = chosen; cand.push_back(f);
                int score = 0;
                for (int p = 0; p < 8; ++p) score += evaluate(partTrain[p], partTest[p], cand);
                if (score > bestScore) { bestScore = score; bestFeat = f; }
            }
            chosen.push_back(bestFeat); used[bestFeat]=1;
        }
        return chosen;
    };

    // sorted all children
    vector<string> allChildren;
    for (auto &kv : byChild) allChildren.push_back(kv.first);
    sort(allChildren.begin(), allChildren.end());
    // byChild map already sorted by key (std::map) but sort anyway

    // convenient
    vector<int> features_all = greedy(allChildren);

    // honest folds
    int right_honest = 0, right_convenient = 0;
    vector<vector<int>> foldFeatures(9);
    for (int fold = 0; fold < 9; ++fold) {
        vector<string> trainChildren, testChildren;
        for (int i = 0; i < (int)allChildren.size(); ++i) {
            if (i % 9 == fold) testChildren.push_back(allChildren[i]);
            else trainChildren.push_back(allChildren[i]);
        }
        sort(trainChildren.begin(), trainChildren.end());
        vector<int> trainIdx = recordsOfChildren(trainChildren);
        vector<int> testIdx = recordsOfChildren(testChildren);
        foldFeatures[fold] = greedy(trainChildren);
        right_honest += evaluate(trainIdx, testIdx, foldFeatures[fold]);
        right_convenient += evaluate(trainIdx, testIdx, features_all);
    }
    // always_chosen intersection
    set<int> inter;
    for (int f : foldFeatures[0]) inter.insert(f);
    for (int fold = 1; fold < 9; ++fold) {
        set<int> s(foldFeatures[fold].begin(), foldFeatures[fold].end());
        set<int> newInter;
        for (int v : inter) if (s.count(v)) newInter.insert(v);
        inter = newInter;
    }
    int always_chosen = (int)inter.size();

    auto arrJson = [&](const vector<int>& v)->string{
        string s = "[";
        for (size_t i=0;i<v.size();++i){ if(i) s+=", "; s+=to_string(v[i]); }
        s += "]"; return s;
    };
    ofstream out("results.json");
    out << "{\n";
    out << "  \"right_honest\": " << right_honest << ",\n";
    out << "  \"right_convenient\": " << right_convenient << ",\n";
    out << "  \"features_all\": " << arrJson(features_all) << ",\n";
    out << "  \"features_fold_0\": " << arrJson(foldFeatures[0]) << ",\n";
    out << "  \"always_chosen\": " << always_chosen << "\n";
    out << "}\n";
    cout << "honest=" << right_honest << " convenient=" << right_convenient << "\n";
    cout << "features_all: " << arrJson(features_all) << "\n";
    for (int f=0;f<9;++f) cout << "fold " << f << ": " << arrJson(foldFeatures[f]) << "\n";
    cout << "always=" << always_chosen << "\n";
    return 0;
}
