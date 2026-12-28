#include <bits/stdc++.h>
using namespace std;

vector<vector<string>> parseCSV(const string& path) {
    ifstream in(path);
    string all((istreambuf_iterator<char>(in)), istreambuf_iterator<char>());
    vector<vector<string>> rows;
    vector<string> row;
    string field;
    bool inQuotes = false;
    bool fieldStarted = false; // to handle empty quoted fields
    // Simple RFC4180 state machine
    size_t i = 0;
    // We need to know if we are at start of field
    bool atFieldStart = true;
    while (i < all.size()) {
        char c = all[i];
        if (inQuotes) {
            if (c == '"') {
                if (i + 1 < all.size() && all[i+1] == '"') {
                    field.push_back('"');
                    i += 2;
                } else {
                    inQuotes = false;
                    i++;
                }
            } else {
                field.push_back(c);
                i++;
            }
        } else {
            if (atFieldStart && c == '"') {
                inQuotes = true;
                atFieldStart = false;
                fieldStarted = true;
                i++;
            } else if (c == ',') {
                row.push_back(field);
                field.clear();
                atFieldStart = true;
                fieldStarted = false;
                i++;
            } else if (c == '\r') {
                // handle CRLF
                if (i + 1 < all.size() && all[i+1] == '\n') i++;
                row.push_back(field);
                field.clear();
                rows.push_back(row);
                row.clear();
                atFieldStart = true;
                fieldStarted = false;
                i++;
            } else if (c == '\n') {
                row.push_back(field);
                field.clear();
                rows.push_back(row);
                row.clear();
                atFieldStart = true;
                fieldStarted = false;
                i++;
            } else {
                field.push_back(c);
                atFieldStart = false;
                i++;
            }
        }
    }
    // last line without newline
    if (!field.empty() || !row.empty() || fieldStarted) {
        row.push_back(field);
        rows.push_back(row);
    }
    return rows;
}

struct Record {
    string child;
    int task;
    vector<double> feat; // 27
};

double meanVec(const vector<double>& v) {
    double s = 0;
    for (double x : v) s += x;
    return s / v.size();
}
double sampleStd(const vector<double>& v, double m) {
    double s = 0;
    for (double x : v) s += (x - m) * (x - m);
    if (v.size() <= 1) return 0.0;
    return sqrt(s / (v.size() - 1));
}

int main() {
    auto rows = parseCSV("movement.csv");
    if (rows.empty()) return 1;
    // header rows[0], expect 29 cols
    vector<Record> recs;
    for (size_t r = 1; r < rows.size(); r++) {
        if (rows[r].empty()) continue;
        if (rows[r].size() != 29) {
            cerr << "bad row " << r << " cols " << rows[r].size() << "\n";
            return 1;
        }
        Record rec;
        rec.child = rows[r][0];
        rec.task = stoi(rows[r][1]);
        rec.feat.resize(27);
        for (int j = 0; j < 27; j++) rec.feat[j] = stod(rows[r][2 + j]);
        recs.push_back(rec);
    }
    // sorted child names
    vector<string> children;
    {
        set<string> s;
        for (auto &r : recs) s.insert(r.child);
        children.assign(s.begin(), s.end());
    }
    sort(children.begin(), children.end()); // set already sorted lexicographically
    unordered_map<string,int> childIndex;
    for (int i = 0; i < (int)children.size(); i++) childIndex[children[i]] = i;
    int F = 27;
    // Precompute own scaling per child: mean/std per feature over its 8 recs
    // map child -> vector<mean>, vector<std>
    vector<vector<double>> ownMean(children.size(), vector<double>(F));
    vector<vector<double>> ownStd(children.size(), vector<double>(F));
    for (int ci = 0; ci < (int)children.size(); ci++) {
        for (int f = 0; f < F; f++) {
            vector<double> vals;
            for (auto &r : recs) if (childIndex[r.child] == ci) vals.push_back(r.feat[f]);
            double m = meanVec(vals);
            ownMean[ci][f] = m;
            ownStd[ci][f] = sampleStd(vals, m);
        }
    }

    // Precompute own-scaled features for all recs
    vector<vector<double>> ownScaled(recs.size(), vector<double>(F));
    for (size_t idx = 0; idx < recs.size(); idx++) {
        int ci = childIndex[recs[idx].child];
        for (int f = 0; f < F; f++) {
            if (ownStd[ci][f] == 0.0) ownScaled[idx][f] = 0.0;
            else ownScaled[idx][f] = (recs[idx].feat[f] - ownMean[ci][f]) / ownStd[ci][f];
        }
    }

    vector<int> correctCommonPerChild(children.size(), 0);
    vector<int> correctOwnPerChild(children.size(), 0);
    int rightCommon = 0, rightOwn = 0;
    // confusion counts common: pair (a<b) count
    map<pair<int,int>, int> confusion;
    vector<int> predCommon(recs.size(), -1);
    vector<int> predOwn(recs.size(), -1);

    for (int fold = 0; fold < 9; fold++) {
        vector<int> trainIdx, testIdx;
        for (size_t idx = 0; idx < recs.size(); idx++) {
            int ci = childIndex[recs[idx].child];
            if (ci % 9 == fold) testIdx.push_back((int)idx);
            else trainIdx.push_back((int)idx);
        }
        // Common scaling from training
        vector<double> trainMean(F), trainStd(F);
        for (int f = 0; f < F; f++) {
            vector<double> vals;
            for (int idx : trainIdx) vals.push_back(recs[idx].feat[f]);
            double m = meanVec(vals);
            trainMean[f] = m;
            trainStd[f] = sampleStd(vals, m);
        }
        auto scaleCommon = [&](int idx, vector<double>& out) {
            out.resize(F);
            for (int f = 0; f < F; f++) {
                if (trainStd[f] == 0.0) out[f] = 0.0;
                else out[f] = (recs[idx].feat[f] - trainMean[f]) / trainStd[f];
            }
        };
        // centroids common
        // tasks 1..7
        vector<vector<double>> centC(8, vector<double>(F, 0.0));
        vector<int> cntC(8, 0);
        for (int idx : trainIdx) {
            int t = recs[idx].task;
            vector<double> sc; scaleCommon(idx, sc);
            for (int f = 0; f < F; f++) centC[t][f] += sc[f];
            cntC[t]++;
        }
        for (int t = 1; t <= 7; t++) if (cntC[t] > 0)
            for (int f = 0; f < F; f++) centC[t][f] /= cntC[t];

        // centroids own (from ownScaled training)
        vector<vector<double>> centO(8, vector<double>(F, 0.0));
        vector<int> cntO(8, 0);
        for (int idx : trainIdx) {
            int t = recs[idx].task;
            for (int f = 0; f < F; f++) centO[t][f] += ownScaled[idx][f];
            cntO[t]++;
        }
        for (int t = 1; t <= 7; t++) if (cntO[t] > 0)
            for (int f = 0; f < F; f++) centO[t][f] /= cntO[t];

        auto predict = [&](const vector<double>& x, const vector<vector<double>>& cent) -> int {
            int bestTask = 1;
            double bestDist = numeric_limits<double>::infinity();
            for (int t = 1; t <= 7; t++) {
                if (cntC[t]==0 && false) {}
                double d = 0;
                for (int f = 0; f < F; f++) {
                    double diff = x[f] - cent[t][f];
                    d += diff * diff;
                }
                if (d < bestDist) { bestDist = d; bestTask = t; }
            }
            return bestTask;
        };
        // Need cnt check for own vs common - both should have all tasks; ignore above
        for (int idx : testIdx) {
            vector<double> sc; scaleCommon(idx, sc);
            int pC = predict(sc, centC);
            int pO = predict(ownScaled[idx], centO);
            predCommon[idx] = pC;
            predOwn[idx] = pO;
            int ci = childIndex[recs[idx].child];
            if (pC == recs[idx].task) { rightCommon++; correctCommonPerChild[ci]++; }
            if (pO == recs[idx].task) { rightOwn++; correctOwnPerChild[ci]++; }
            if (pC != recs[idx].task) {
                int a = min(recs[idx].task, pC);
                int b = max(recs[idx].task, pC);
                confusion[{a,b}]++;
            }
        }
    }

    int childrenBetter = 0, childrenWorse = 0;
    for (size_t i = 0; i < children.size(); i++) {
        if (correctOwnPerChild[i] > correctCommonPerChild[i]) childrenBetter++;
        else if (correctOwnPerChild[i] < correctCommonPerChild[i]) childrenWorse++;
    }
    // mixed_up: iterate lexicographically, keep strictly greater
    int bestA = -1, bestB = -1, bestCount = -1;
    for (auto &kv : confusion) { // map sorted
        if (kv.second > bestCount) { bestCount = kv.second; bestA = kv.first.first; bestB = kv.first.second; }
    }

    // Write results.json
    ofstream out("results.json");
    out << "{\n";
    out << "  \"right_common\": " << rightCommon << ",\n";
    out << "  \"right_own\": " << rightOwn << ",\n";
    out << "  \"children_better\": " << childrenBetter << ",\n";
    out << "  \"children_worse\": " << childrenWorse << ",\n";
    out << "  \"mixed_up\": [" << bestA << ", " << bestB << ", " << bestCount << "]\n";
    out << "}\n";
    cerr << "records=" << recs.size() << " children=" << children.size()
         << " right_common=" << rightCommon << " right_own=" << rightOwn
         << " better=" << childrenBetter << " worse=" << childrenWorse
         << " mixed=[" << bestA << "," << bestB << "," << bestCount << "]\n";
    return 0;
}
