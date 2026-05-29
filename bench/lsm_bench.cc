// Copyright 2026 The LevelDB Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file. See the AUTHORS file for names of contributors.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>
#include <cstdlib>

#include "db/lsm_export.h"
#include "leveldb/cache.h"
#include "leveldb/db.h"
#include "leveldb/filter_policy.h"
#include "leveldb/options.h"
#include "leveldb/write_batch.h"

namespace {

using Clock = std::chrono::steady_clock;

const char* kTraceColumns[] = {
    "run_id",          "dataset",              "workload",
    "seed",            "query_id",             "timestamp_us",
    "window_id",       "phase",                "query_type",
    "key_start",       "key_end",              "range_len",
    "is_drift_phase",  "latency_us",           "logical_cost",
    "levels_checked",  "candidate_sstables",   "bloom_checks",
    "bloom_positives", "bloom_negatives",      "block_cache_hits",
    "block_cache_misses", "hit_level",         "range_overlap_sstables",
    "estimated_iterator_count", "actual_iterator_count",
    "iterator_seek_count",      "iterator_next_count",
    "iterator_merge_fan_in",    "scanned_entries",
    "bytes_read",               "candidate_sstables_L0",
    "candidate_sstables_L1",    "candidate_sstables_L2",
    "candidate_sstables_L3",    "candidate_sstables_L4",
    "candidate_sstables_L5",    "candidate_sstables_L6",
    "candidate_bytes",          "point_lookup_kind",
    "point_lookup_found"};

const char* kStateColumns[] = {
    "run_id",          "dataset",          "workload",
    "seed",            "window_id",        "timestamp_us",
    "num_levels",      "num_files_total",  "num_files_L0",
    "num_files_L1",    "num_files_L2",     "num_files_L3",
    "num_files_L4",    "num_files_L5",     "num_files_L6",
    "bytes_L0",        "bytes_L1",         "bytes_L2",
    "bytes_L3",        "bytes_L4",         "bytes_L5",
    "bytes_L6",        "level_fullness_L0", "level_fullness_L1",
    "level_fullness_L2", "level_fullness_L3", "level_fullness_L4",
    "level_fullness_L5", "level_fullness_L6", "overlap_mean",
    "overlap_max",     "l0_overlap_degree", "compaction_backlog",
    "pending_compaction_bytes", "cache_hit_rate", "bloom_positive_rate",
    "bloom_false_positive_rate", "recent_write_rate", "recent_read_rate",
    "compaction_activity"};

std::string Trim(const std::string& s) {
  const size_t begin = s.find_first_not_of(" \t\r\n");
  if (begin == std::string::npos) return "";
  const size_t end = s.find_last_not_of(" \t\r\n");
  return s.substr(begin, end - begin + 1);
}

std::string StripQuotes(const std::string& s) {
  if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') ||
                        (s.front() == '\'' && s.back() == '\''))) {
    return s.substr(1, s.size() - 2);
  }
  return s;
}

std::vector<std::string> SplitCsvLine(const std::string& line) {
  std::vector<std::string> parts;
  std::string current;
  bool quoted = false;
  for (char c : line) {
    if (c == '"') {
      quoted = !quoted;
    } else if (c == ',' && !quoted) {
      parts.push_back(current);
      current.clear();
    } else {
      current.push_back(c);
    }
  }
  parts.push_back(current);
  return parts;
}

std::string CsvEscape(const std::string& value) {
  if (value.find_first_of(",\"\n\r") == std::string::npos) return value;
  std::string out = "\"";
  for (char c : value) {
    if (c == '"') out.push_back('"');
    out.push_back(c);
  }
  out.push_back('"');
  return out;
}

std::string FixedKey(uint64_t value) {
  std::ostringstream out;
  out << std::setw(18) << std::setfill('0') << value;
  return out.str();
}

uint64_t ParseFixedKey(const std::string& key) {
  uint64_t value = 0;
  for (char c : key) {
    if (c >= '0' && c <= '9') {
      value = value * 10 + static_cast<uint64_t>(c - '0');
    }
  }
  return value;
}

[[noreturn]] void Die(const std::string& message) {
  std::cerr << "[ERROR] " << message << "\n";
  std::exit(1);
}

uint64_t NowMicros() {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             Clock::now().time_since_epoch())
      .count();
}

class Config {
 public:
  explicit Config(const std::string& path) { Load(path); }

  std::string GetString(const std::string& key,
                        const std::string& fallback) const {
    auto it = values_.find(key);
    return it == values_.end() ? fallback : it->second;
  }

  int GetInt(const std::string& key, int fallback) const {
    auto it = values_.find(key);
    if (it == values_.end()) return fallback;
    const std::string& value = it->second;
    const size_t pos = value.find_first_of("-0123456789");
    return pos == std::string::npos ? fallback : std::stoi(value.substr(pos));
  }

  double GetDouble(const std::string& key, double fallback) const {
    auto it = values_.find(key);
    if (it == values_.end()) return fallback;
    const std::string& value = it->second;
    const size_t pos = value.find_first_of("-0123456789");
    return pos == std::string::npos ? fallback : std::stod(value.substr(pos));
  }

  bool GetBool(const std::string& key, bool fallback) const {
    auto it = values_.find(key);
    if (it == values_.end()) return fallback;
    return it->second == "true" || it->second == "True";
  }

  std::vector<int> GetIntList(const std::string& key,
                              const std::vector<int>& fallback) const {
    auto it = values_.find(key);
    if (it == values_.end()) return fallback;
    std::vector<int> parsed;
    std::string current;
    for (char c : it->second) {
      if ((c >= '0' && c <= '9') || c == '-') {
        current.push_back(c);
      } else if (!current.empty()) {
        parsed.push_back(std::stoi(current));
        current.clear();
      }
    }
    if (!current.empty()) parsed.push_back(std::stoi(current));
    return parsed.empty() ? fallback : parsed;
  }

 private:
  void Load(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
      Die("cannot open config: " + path);
    }
    std::vector<std::pair<int, std::string>> stack;
    std::string line;
    while (std::getline(in, line)) {
      const size_t comment = line.find('#');
      if (comment != std::string::npos) line = line.substr(0, comment);
      if (Trim(line).empty()) continue;
      const int indent = static_cast<int>(line.find_first_not_of(' '));
      const std::string trimmed = Trim(line);
      const size_t colon = trimmed.find(':');
      if (colon == std::string::npos) continue;
      const std::string key = Trim(trimmed.substr(0, colon));
      std::string value = Trim(trimmed.substr(colon + 1));
      while (!stack.empty() && indent <= stack.back().first) {
        stack.pop_back();
      }
      std::string full_key;
      for (const auto& parent : stack) {
        if (!full_key.empty()) full_key += ".";
        full_key += parent.second;
      }
      if (!full_key.empty()) full_key += ".";
      full_key += key;
      if (value.empty()) {
        stack.push_back({indent, key});
      } else {
        values_[full_key] = StripQuotes(value);
      }
    }
  }

  std::map<std::string, std::string> values_;
};

struct Record {
  std::string key;
  std::string value;
};

struct WindowPhase {
  std::string phase;
  bool is_drift = false;
};

WindowPhase PhaseForWindow(const Config& config, int window) {
  std::vector<int> drift = config.GetIntList("drift.drift_windows", {31, 50});
  if (drift.size() == 1) drift.push_back(drift[0]);
  if (drift[0] > drift[1]) std::swap(drift[0], drift[1]);
  const int drift_begin = drift[0];
  const int drift_end = drift[1];
  if (window < drift_begin) return {"pre_drift", false};
  if (window <= drift_end) return {"drift", true};
  return {"post_drift", false};
}

size_t PercentileIndex(size_t size, int percent) {
  if (size <= 1) return 0;
  percent = std::max(0, std::min(100, percent));
  return static_cast<size_t>((static_cast<uint64_t>(size - 1) * percent) / 100);
}

std::pair<size_t, size_t> QueryKeyBounds(const Config& config,
                                         const WindowPhase& phase,
                                         size_t key_count) {
  if (key_count == 0) return {0, 0};
  const std::string scenario = config.GetString("drift.scenario", "");
  const bool default_enabled = scenario == "workload" || scenario == "mixed";
  if (!config.GetBool("workload.hotspot_shift.enabled", default_enabled)) {
    return {0, key_count - 1};
  }

  std::vector<int> bounds;
  if (phase.phase == "pre_drift") {
    bounds = config.GetIntList("workload.hotspot_shift.pre_drift_percent",
                               {0, 20});
  } else if (phase.phase == "drift") {
    bounds =
        config.GetIntList("workload.hotspot_shift.drift_percent", {60, 90});
  } else {
    bounds = config.GetIntList("workload.hotspot_shift.post_drift_percent",
                               {60, 90});
  }
  if (bounds.size() == 1) bounds.push_back(bounds[0]);
  if (bounds.empty()) bounds = {0, 100};
  if (bounds[0] > bounds[1]) std::swap(bounds[0], bounds[1]);

  const size_t begin = PercentileIndex(key_count, bounds[0]);
  const size_t end = std::max(begin, PercentileIndex(key_count, bounds[1]));
  return {begin, end};
}

void WriteHeader(std::ofstream* out, const char* const* columns, size_t count) {
  for (size_t i = 0; i < count; i++) {
    if (i > 0) *out << ",";
    *out << columns[i];
  }
  *out << "\n";
}

void WriteRow(std::ofstream* out, const std::vector<std::string>& values) {
  for (size_t i = 0; i < values.size(); i++) {
    if (i > 0) *out << ",";
    *out << CsvEscape(values[i]);
  }
  *out << "\n";
}

std::vector<Record> LoadDataset(const std::string& path) {
  std::ifstream in(path);
  if (!in) Die("cannot open dataset: " + path);
  std::string line;
  std::getline(in, line);  // header
  std::vector<Record> records;
  while (std::getline(in, line)) {
    std::vector<std::string> parts = SplitCsvLine(line);
    if (parts.empty() || parts[0].empty()) continue;
    Record record;
    record.key = parts[0];
    record.value = parts.size() > 1 ? parts[1] : "";
    records.push_back(record);
  }
  return records;
}

void LoadIntoDb(leveldb::DB* db, const std::vector<Record>& records,
                int batch_size) {
  leveldb::WriteOptions write_options;
  leveldb::WriteBatch batch;
  int pending = 0;
  for (const Record& record : records) {
    batch.Put(record.key, record.value);
    pending++;
    if (pending >= batch_size) {
      leveldb::Status s = db->Write(write_options, &batch);
      if (!s.ok()) Die(s.ToString());
      batch.Clear();
      pending = 0;
    }
  }
  if (pending > 0) {
    leveldb::Status s = db->Write(write_options, &batch);
    if (!s.ok()) Die(s.ToString());
  }
}

double LevelFullness(int level, int64_t bytes) {
  const double base = 10.0 * 1024.0 * 1024.0;
  double target = base;
  for (int i = 1; i < level; i++) target *= 10.0;
  if (level == 0) target = 4.0;
  return level == 0 ? bytes : bytes / target;
}

void WriteStateSnapshot(std::ofstream* out, const std::string& run_id,
                        const std::string& dataset, const std::string& workload,
                        int seed, int window_id, int recent_reads,
                        int recent_writes, leveldb::DB* db) {
  leveldb::LsmStateExport state;
  leveldb::ExportLsmState(db, &state);
  int num_files_total = 0;
  int64_t compaction_activity = 0;
  for (int level = 0; level < leveldb::config::kNumLevels; level++) {
    num_files_total += state.files_per_level[level];
    compaction_activity += state.compaction_stats[level].bytes_read;
    compaction_activity += state.compaction_stats[level].bytes_written;
  }

  int overlap_pairs = 0;
  int max_overlap = 0;
  for (const auto& a : state.files) {
    int overlaps = 0;
    for (const auto& b : state.files) {
      if (a.file_number == b.file_number) continue;
      if (!(a.largest_key < b.smallest_key || a.smallest_key > b.largest_key)) {
        overlaps++;
      }
    }
    overlap_pairs += overlaps;
    max_overlap = std::max(max_overlap, overlaps);
  }
  const double overlap_mean =
      state.files.empty() ? 0.0 : overlap_pairs / static_cast<double>(state.files.size());

  std::vector<std::string> row = {
      run_id,
      dataset,
      workload,
      std::to_string(seed),
      std::to_string(window_id),
      std::to_string(NowMicros()),
      std::to_string(state.num_levels),
      std::to_string(num_files_total)};
  for (int level = 0; level < leveldb::config::kNumLevels; level++) {
    row.push_back(std::to_string(state.files_per_level[level]));
  }
  for (int level = 0; level < leveldb::config::kNumLevels; level++) {
    row.push_back(std::to_string(state.bytes_per_level[level]));
  }
  for (int level = 0; level < leveldb::config::kNumLevels; level++) {
    row.push_back(std::to_string(LevelFullness(level, state.bytes_per_level[level])));
  }
  row.push_back(std::to_string(overlap_mean));
  row.push_back(std::to_string(max_overlap));
  row.push_back(std::to_string(state.files_per_level[0]));
  row.push_back(state.needs_compaction ? "1" : "0");
  row.push_back(std::to_string(state.max_next_level_overlapping_bytes));
  row.push_back("NA");
  row.push_back("NA");
  row.push_back("NA");
  row.push_back(std::to_string(recent_writes));
  row.push_back(std::to_string(recent_reads));
  row.push_back(std::to_string(compaction_activity));
  WriteRow(out, row);
}

}  // namespace

int main(int argc, char** argv) {
    std::string config_path = "configs/run_default.yaml";
    std::string out_dir;
    for (int i = 1; i < argc; i++) {
      const std::string arg = argv[i];
      if (arg == "--config" && i + 1 < argc) {
        config_path = argv[++i];
      } else if (arg == "--out" && i + 1 < argc) {
        out_dir = argv[++i];
      }
    }

    Config config(config_path);
    const std::string run_id = config.GetString("run_id", "run_001");
    const int seed = config.GetInt("seed", 0);
    const std::string dataset_name = config.GetString("dataset.name", "Syn-U");
    const std::string dataset_path =
        config.GetString("dataset.path", "data/synthetic/Syn-U.csv");
    const std::string workload = config.GetString("workload.name", "uniform");
    if (out_dir.empty()) out_dir = config.GetString("output_dir", "outputs/run_001");

    std::error_code fs_error;
    std::filesystem::create_directories(out_dir + "/raw", fs_error);
    if (fs_error) Die(fs_error.message());
    std::filesystem::copy_file(
        config_path, out_dir + "/config.yaml",
        std::filesystem::copy_options::overwrite_existing, fs_error);
    if (fs_error) Die(fs_error.message());

    std::vector<Record> records = LoadDataset(dataset_path);
    if (records.empty()) Die("dataset has no records");
    std::vector<std::string> keys;
    std::set<std::string> key_set;
    keys.reserve(records.size());
    for (const Record& record : records) {
      keys.push_back(record.key);
      key_set.insert(record.key);
    }
    std::sort(keys.begin(), keys.end());

    leveldb::Options options;
    options.create_if_missing = config.GetBool("leveldb.create_if_missing", true);
    options.compression = config.GetBool("leveldb.compression", false)
                              ? leveldb::kSnappyCompression
                              : leveldb::kNoCompression;
    options.write_buffer_size =
        static_cast<size_t>(config.GetInt("leveldb.write_buffer_size_mb", 64)) *
        1024 * 1024;
    options.max_file_size =
        static_cast<size_t>(config.GetInt("leveldb.max_file_size_mb", 8)) *
        1024 * 1024;
    options.block_size =
        static_cast<size_t>(config.GetInt("leveldb.block_size_kb", 4)) * 1024;
    options.block_restart_interval =
        config.GetInt("leveldb.restart_interval", 16);
    leveldb::Cache* cache = leveldb::NewLRUCache(
        static_cast<size_t>(config.GetInt("leveldb.block_cache_mb", 512)) *
        1024 * 1024);
    options.block_cache = cache;
    const int bloom_bits = config.GetInt("leveldb.bloom_bits_per_key", 10);
    const leveldb::FilterPolicy* filter_policy =
        bloom_bits > 0 ? leveldb::NewBloomFilterPolicy(bloom_bits) : nullptr;
    options.filter_policy = filter_policy;

    const std::string db_path = out_dir + "/leveldb_state";
    leveldb::DestroyDB(db_path, options);
    leveldb::DB* db = nullptr;
    leveldb::Status status = leveldb::DB::Open(options, db_path, &db);
    if (!status.ok()) Die(status.ToString());

    LoadIntoDb(db, records, config.GetInt("load.batch_size", 1000));
    if (config.GetBool("load.compact_after_load", false)) {
      db->CompactRange(nullptr, nullptr);
    }

    std::ofstream trace(out_dir + "/raw/query_trace.csv");
    std::ofstream snapshots(out_dir + "/raw/state_snapshots.csv");
    WriteHeader(&trace, kTraceColumns, std::size(kTraceColumns));
    WriteHeader(&snapshots, kStateColumns, std::size(kStateColumns));

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    const int num_windows = config.GetInt("workload.num_windows", 100);
    const int queries_per_window =
        config.GetInt("workload.queries_per_window", 1000);
    const double point_ratio = config.GetDouble("workload.point_ratio", 0.5);
    const double positive_ratio =
        config.GetDouble("workload.point_positive_ratio", 0.8);
    std::vector<std::vector<int>> range_buckets = {
        config.GetIntList("workload.range_lengths.short", {10, 100}),
        config.GetIntList("workload.range_lengths.medium", {100, 1000}),
        config.GetIntList("workload.range_lengths.long", {1000, 10000}),
        config.GetIntList("workload.range_lengths.very_long", {})};
    range_buckets.erase(std::remove_if(range_buckets.begin(), range_buckets.end(),
                                       [](const std::vector<int>& bucket) {
                                         return bucket.empty();
                                       }),
                        range_buckets.end());
    for (std::vector<int>& bucket : range_buckets) {
      if (bucket.size() == 1) bucket.push_back(bucket[0]);
      if (bucket[0] > bucket[1]) std::swap(bucket[0], bucket[1]);
    }
    std::uniform_int_distribution<size_t> range_bucket_dist(
        0, range_buckets.size() - 1);

    uint64_t query_id = 0;
    uint64_t write_key = ParseFixedKey(keys.back()) + 1;
    const int burst_pre = config.GetInt("workload.write_burst.pre_drift", 0);
    const int burst_drift = config.GetInt("workload.write_burst.drift", 10);
    const int burst_post = config.GetInt("workload.write_burst.post_drift", 0);
    const int burst_value_size =
        config.GetInt("workload.write_burst.value_size_bytes", 128);
    const bool burst_enabled =
        config.GetBool("workload.write_burst.enabled", false);
    WriteStateSnapshot(&snapshots, run_id, dataset_name, workload, seed, 0, 0, 0,
                       db);

    for (int window = 1; window <= num_windows; window++) {
      WindowPhase phase = PhaseForWindow(config, window);
      int recent_reads = 0;
      int recent_writes = 0;
      int burst_writes = 0;
      if (burst_enabled) {
        if (phase.phase == "pre_drift") {
          burst_writes = burst_pre;
        } else if (phase.phase == "drift") {
          burst_writes = burst_drift;
        } else {
          burst_writes = burst_post;
        }
      } else if (phase.is_drift &&
                 config.GetString("drift.scenario", "") != "workload") {
        burst_writes = 10;
      }
      if (burst_writes > 0) {
        const std::string burst_value(burst_value_size, 'w');
        for (int i = 0; i < burst_writes; i++) {
          const std::string key = FixedKey(write_key++);
          db->Put(leveldb::WriteOptions(), key, burst_value);
          keys.push_back(key);
          recent_writes++;
        }
        std::sort(keys.begin(), keys.end());
      }
      for (int q = 0; q < queries_per_window; q++) {
        query_id++;
        const bool point = unit(rng) < point_ratio;
        std::string start_key;
        std::string end_key;
        int range_len = 0;
        bool intended_positive_lookup = false;
        const auto query_bounds = QueryKeyBounds(config, phase, keys.size());
        std::uniform_int_distribution<size_t> key_dist(query_bounds.first,
                                                       query_bounds.second);
        if (point) {
          if (unit(rng) < positive_ratio) {
            intended_positive_lookup = true;
            start_key = keys[key_dist(rng)];
          } else {
            start_key = FixedKey(write_key + key_dist(rng) + query_id);
          }
          end_key = start_key;
        } else {
          const size_t index = key_dist(rng);
          const std::vector<int>& bucket =
              range_buckets[range_bucket_dist(rng)];
          std::uniform_int_distribution<int> range_len_dist(bucket[0],
                                                            bucket[1]);
          range_len = range_len_dist(rng);
          start_key = keys[index];
          const size_t end_index =
              std::min(keys.size() - 1, index + static_cast<size_t>(range_len));
          end_key = keys[end_index];
        }

        leveldb::LsmQueryEstimate estimate =
            leveldb::EstimateLsmQuery(db, start_key, end_key);
        const uint64_t begin = NowMicros();
        std::string value;
        int seek_count = 0;
        int next_count = 0;
        int scanned_entries = 0;
        bool ok = false;
        if (point) {
          status = db->Get(leveldb::ReadOptions(), start_key, &value);
          ok = status.ok();
        } else {
          leveldb::Iterator* it = db->NewIterator(leveldb::ReadOptions());
          seek_count = 1;
          for (it->Seek(start_key); it->Valid() && it->key().ToString() <= end_key;
               it->Next()) {
            next_count++;
            scanned_entries++;
          }
          status = it->status();
          ok = status.ok();
          delete it;
        }
        const uint64_t latency = NowMicros() - begin;
        recent_reads++;

        WriteRow(&trace,
                 {run_id,
                  dataset_name,
                  workload,
                  std::to_string(seed),
                  std::to_string(query_id),
                  std::to_string(NowMicros()),
                  std::to_string(window),
                  phase.phase,
                  point ? "point" : "range",
                  start_key,
                  end_key,
                  std::to_string(range_len),
                  phase.is_drift ? "1" : "0",
                  std::to_string(latency),
                  std::to_string(point ? estimate.candidate_sstables
                                       : scanned_entries),
                  std::to_string(estimate.levels_checked),
                  std::to_string(estimate.candidate_sstables),
                  "NA",
                  "NA",
                  "NA",
                  "NA",
                  "NA",
                  ok ? "0" : "NA",
                  std::to_string(estimate.range_overlap_sstables),
                  std::to_string(estimate.estimated_iterator_count),
                  point ? "NA" : std::to_string(estimate.estimated_iterator_count),
                  std::to_string(seek_count),
                  std::to_string(next_count),
                  std::to_string(estimate.estimated_iterator_merge_fan_in),
                  std::to_string(scanned_entries),
                  "NA",
                  std::to_string(estimate.candidate_sstables_per_level[0]),
                  std::to_string(estimate.candidate_sstables_per_level[1]),
                  std::to_string(estimate.candidate_sstables_per_level[2]),
                  std::to_string(estimate.candidate_sstables_per_level[3]),
                  std::to_string(estimate.candidate_sstables_per_level[4]),
                  std::to_string(estimate.candidate_sstables_per_level[5]),
                  std::to_string(estimate.candidate_sstables_per_level[6]),
                  std::to_string(estimate.candidate_bytes),
                  point ? (intended_positive_lookup ? "positive" : "negative")
                        : "NA",
                  point ? (ok ? "1" : "0") : "NA"});
      }
      WriteStateSnapshot(&snapshots, run_id, dataset_name, workload, seed, window,
                         recent_reads, recent_writes, db);
    }

    std::ofstream metadata(out_dir + "/metadata.json");
    metadata << "{\n"
             << "  \"run_id\": \"" << run_id << "\",\n"
             << "  \"dataset\": \"" << dataset_name << "\",\n"
             << "  \"workload\": \"" << workload << "\",\n"
             << "  \"seed\": " << seed << ",\n"
             << "  \"num_records\": " << records.size() << ",\n"
             << "  \"query_count\": " << query_id << ",\n"
             << "  \"na_counters\": [\"bloom_checks\", \"bloom_positives\", "
                "\"bloom_negatives\", \"block_cache_hits\", "
                "\"block_cache_misses\", \"bytes_read\"]\n"
             << "}\n";

    delete db;
    delete cache;
    delete filter_policy;
    std::cout << "[OK] wrote " << query_id << " queries to " << out_dir
              << "/raw/query_trace.csv\n";
    return 0;
}
