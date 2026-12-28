#include <bits/stdc++.h>
using namespace std;

struct Rec {
    string child;
    int task;
    vector<double> raw; //27
    vector<double> scaled;
};

// Parse one CSV line per RFC4180
vector<string> parseCSVLine(const string &line) {
    vector<string> fields;
    string cur;
    bool inQuotes = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (inQuotes) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i+1] == '"') {
                    cur.push_back('"');
                    ++i;
                } else {
                    inQuotes = false;
                }
            } else {
                cur.push_back(c);
            }
        } else {
            if (c == '"') {
                inQuotes = true;
            } else if (c == ',') {
                fields.push_back(cur);
                cur.clear();
            } else {
                cur.push_back(c);
            }
        }
    }
    fields.push_back(cur);
    return fields;
}

double euclid(const vector<double> &a, const vector<double> &b) {
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = a[i] - b[i];
        s += d * d;
    }
    return sqrt(s);
}

int winnerNode(const vector<double> &x, const vector<vector<double>> &nodes) {
    int best = -1;
    double bestd = 1e300;
    for (int i = 0; i < (int)nodes.size(); ++i) {
        double d = euclid(x, nodes[i]);
        if (d < bestd) { // strict: smaller node wins tie because iterate increasing
            bestd = d; best = i;
        }
    }
    return best;
}

// returns pair (best, second) by (distance, node number)
pair<int,int> bestSecond(const vector<double> &x, const vector<vector<double>> &nodes) {
    vector<pair<double,int>> v;
    for (int i = 0; i < (int)nodes.size(); ++i) v.push_back({euclid(x, nodes[i]), i});
    sort(v.begin(), v.end(), [](auto &a, auto &b){
        if (a.first != b.first) return a.first < b.first;
        return a.second < b.second;
    });
    return {v[0].second, v[1].second};
}

vector<vector<double>> trainSOM(const vector<Rec> &recs, const vector<int> &idx) {
    int n = (int)idx.size();
    int D = 27;
    vector<vector<double>> nodes(25, vector<double>(D));
    for (int i = 0; i < 25; ++i) {
        int recIdx = (int)((i * (long long)n) / 25); // floor
        nodes[i] = recs[idx[recIdx]].scaled;
    }
    vector<int> winners(n);
    for (int t = 0; t < 50; ++t) {
        double s = 2.5 - 2.0 * t / 49.0;
        for (int k = 0; k < n; ++k) {
            winners[k] = winnerNode(recs[idx[k]].scaled, nodes);
        }
        vector<vector<double>> newNodes(25, vector<double>(D, 0.0));
        vector<double> denom(25, 0.0);
        for (int i = 0; i < 25; ++i) {
            int ri = i / 5, ci = i % 5;
            for (int k = 0; k < n; ++k) {
                int w = winners[k];
                int rw = w / 5, cw = w % 5;
                double dr = (double)ri - rw;
                double dc = (double)ci - cw;
                double d2 = dr*dr + dc*dc;
                double wgt = exp(-d2 / (2.0 * s * s));
                denom[i] += wgt;
                for (int j = 0; j < D; ++j) newNodes[i][j] += wgt * recs[idx[k]].scaled[j];
            }
        }
        for (int i = 0; i < 25; ++i)
            for (int j = 0; j < D; ++j)
                newNodes[i][j] /= denom[i];
        nodes = newNodes;
    }
    return nodes;
}

bool neighbours(int a, int b) {
    int dr = abs(a/5 - b/5);
    int dc = abs(a%5 - b%5);
    return dr <= 1 && dc <= 1 && !(dr==0 && dc==0);
}

int majorityTask(const array<int,8> &cnt) {
    // tasks 1..7, cnt index task
    int bestTask = -1, bestCnt = -1;
    for (int t = 1; t <= 7; ++t) {
        if (cnt[t] > bestCnt) { bestCnt = cnt[t]; bestTask = t; }
    }
    return bestTask;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    ifstream in("movement.csv");
    if (!in) { cerr << "no movement.csv\n"; return 1; }
    string line;
    if (!getline(in, line)) return 1; // header
    vector<Rec> recs;
    while (getline(in, line)) {
        if (line.empty()) continue;
        // handle possible \r
        if (!line.empty() && line.back() == '\r') line.pop_back();
        vector<string> f = parseCSVLine(line);
        if (f.size() < 2 + 27) { cerr << "bad line fields=" << f.size() << "\n"; return 1; }
        Rec r;
        r.child = f[0];
        r.task = stoi(f[1]);
        r.raw.resize(27);
        for (int j = 0; j < 27; ++j) r.raw[j] = stod(f[2+j]);
        r.scaled.assign(27, 0.0);
        recs.push_back(move(r));
    }
    // scaling per child
    map<string, vector<int>> byChild;
    for (int i = 0; i < (int)recs.size(); ++i) byChild[recs[i].child].push_back(i);
    for (auto &kv : byChild) {
        auto &ids = kv.second;
        int m = ids.size();
        for (int j = 0; j < 27; ++j) {
            double mean = 0;
            for (int id : ids) mean += recs[id].raw[j];
            mean /= m;
            double varSum = 0;
            for (int id : ids) { double d = recs[id].raw[j]-mean; varSum += d*d; }
            double sd = (m > 1) ? sqrt(varSum / (m - 1)) : 0.0;
            for (int id : ids) {
                recs[id].scaled[j] = (sd == 0.0) ? 0.0 : (recs[id].raw[j] - mean) / sd;
            }
        }
    }

    // Part 1
    vector<int> allIdx;
    for (int i = 0; i < (int)recs.size(); ++i) allIdx.push_back(i);
    auto nodes1 = trainSOM(recs, allIdx);
    double qsum = 0;
    int topoBad = 0;
    vector<int> winCount(25, 0);
    for (int id : allIdx) {
        auto bs = bestSecond(recs[id].scaled, nodes1);
        qsum += euclid(recs[id].scaled, nodes1[bs.first]);
        winCount[bs.first]++;
        if (!neighbours(bs.first, bs.second)) topoBad++;
    }
    double quantization_error = qsum / recs.size();
    double topographic_error = (double)topoBad / recs.size();
    int empty_nodes = 0;
    for (int c : winCount) if (c == 0) empty_nodes++;

    // Part 2 folds
    vector<string> sortedChildren;
    for (auto &kv : byChild) sortedChildren.push_back(kv.first);
    sort(sortedChildren.begin(), sortedChildren.end());
    map<string,int> childNum;
    for (int i = 0; i < (int)sortedChildren.size(); ++i) childNum[sortedChildren[i]] = i;

    long long right_by_node = 0;
    long long right_by_group = 0;

    for (int fold = 0; fold < 9; ++fold) {
        vector<int> trainIdx, testIdx;
        for (int i = 0; i < (int)recs.size(); ++i) {
            int fn = childNum[recs[i].child] % 9;
            if (fn == fold) testIdx.push_back(i);
            else trainIdx.push_back(i);
        }
        auto nodes = trainSOM(recs, trainIdx);

        // node majorities
        array<array<int,8>,25> nodeCnt{};
        for (auto &a : nodeCnt) a.fill(0);
        for (int id : trainIdx) {
            int w = winnerNode(recs[id].scaled, nodes);
            nodeCnt[w][recs[id].task]++;
        }
        vector<int> nodePred(25, -1);
        vector<char> nodeHas(25, 0);
        for (int i = 0; i < 25; ++i) {
            int tot = 0; for (int t=1;t<=7;++t) tot += nodeCnt[i][t];
            if (tot > 0) { nodeHas[i]=1; nodePred[i]=majorityTask(nodeCnt[i]); }
        }
        for (int id : testIdx) {
            int w = winnerNode(recs[id].scaled, nodes);
            if (nodeHas[w] && nodePred[w] == recs[id].task) right_by_node++;
        }

        // hierarchical grouping to 7 groups
        double distMat[25][25];
        for (int i=0;i<25;++i) for(int j=0;j<25;++j) distMat[i][j]=euclid(nodes[i], nodes[j]);
        vector<vector<int>> groups;
        for (int i=0;i<25;++i) groups.push_back({i});
        while (groups.size() > 7) {
            double bestAvg = 1e300;
            pair<int,int> bestKey = {1000,1000};
            int bestA=-1, bestB=-1;
            for (int a=0;a<(int)groups.size();++a) {
                for (int b=a+1;b<(int)groups.size();++b) {
                    double sum=0;
                    for (int u: groups[a]) for (int v: groups[b]) sum += distMat[u][v];
                    double avg = sum / ((double)groups[a].size() * groups[b].size());
                    int m1 = *min_element(groups[a].begin(), groups[a].end());
                    int m2 = *min_element(groups[b].begin(), groups[b].end());
                    pair<int,int> key = min(m1,m2) < max(m1,m2) ? make_pair(min(m1,m2), max(m1,m2)) : make_pair(min(m1,m2), max(m1,m2));
                    // key is sorted pair
                    if (avg < bestAvg || (avg == bestAvg && key < bestKey)) {
                        bestAvg = avg; bestKey = key; bestA = a; bestB = b;
                    }
                }
            }
            // merge bestB into bestA
            vector<int> merged = groups[bestA];
            merged.insert(merged.end(), groups[bestB].begin(), groups[bestB].end());
            sort(merged.begin(), merged.end());
            groups.erase(groups.begin() + bestB);
            groups.erase(groups.begin() + bestA);
            groups.push_back(merged);
        }
        vector<int> nodeToGroup(25, -1);
        for (int gi=0; gi<(int)groups.size(); ++gi)
            for (int node: groups[gi]) nodeToGroup[node]=gi;
        // group majorities
        int G = groups.size();
        vector<array<int,8>> groupCnt(G);
        for (auto &a: groupCnt) a.fill(0);
        for (int id: trainIdx) {
            int w = winnerNode(recs[id].scaled, nodes);
            groupCnt[nodeToGroup[w]][recs[id].task]++;
        }
        vector<int> groupPred(G, -1);
        vector<char> groupHas(G, 0);
        for (int gi=0; gi<G; ++gi) {
            int tot=0; for(int t=1;t<=7;++t) tot+=groupCnt[gi][t];
            if (tot>0) { groupHas[gi]=1; groupPred[gi]=majorityTask(groupCnt[gi]); }
        }
        for (int id: testIdx) {
            int w = winnerNode(recs[id].scaled, nodes);
            int gi = nodeToGroup[w];
            if (groupHas[gi] && groupPred[gi]==recs[id].task) right_by_group++;
        }
    }

    ofstream out("results.json");
    out << "{\n";
    out << "  \"quantization_error\": " << setprecision(17) << quantization_error << ",\n";
    out << "  \"topographic_error\": " << topographic_error << ",\n";
    out << "  \"empty_nodes\": " << empty_nodes << ",\n";
    out << "  \"right_by_node\": " << right_by_node << ",\n";
    out << "  \"right_by_group\": " << right_by_group << "\n";
    out << "}\n";
    cout << "quantization_error=" << setprecision(17) << quantization_error << " topographic_error=" << topographic_error << " empty_nodes=" << empty_nodes << " right_by_node=" << right_by_node << " right_by_group=" << right_by_group << "\n";
    return 0;
}
