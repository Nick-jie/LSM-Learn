// Copyright 2026 The LevelDB Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file. See the AUTHORS file for names of contributors.
//
// Internal export helpers for the LSM-Learn research prototype. These helpers
// are intentionally kept outside the public leveldb::DB API.

#ifndef STORAGE_LEVELDB_DB_LSM_EXPORT_H_
#define STORAGE_LEVELDB_DB_LSM_EXPORT_H_

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "db/dbformat.h"
#include "leveldb/db.h"
#include "leveldb/slice.h"

namespace leveldb {

struct LsmFileMetaExport {
  int level = 0;
  uint64_t file_number = 0;
  uint64_t file_size = 0;
  std::string smallest_key;
  std::string largest_key;
};

struct LsmCompactionStatsExport {
  int64_t micros = 0;
  int64_t bytes_read = 0;
  int64_t bytes_written = 0;
};

struct LsmStateExport {
  int num_levels = config::kNumLevels;
  std::vector<LsmFileMetaExport> files;
  std::array<int, config::kNumLevels> files_per_level{};
  std::array<int64_t, config::kNumLevels> bytes_per_level{};
  std::array<LsmCompactionStatsExport, config::kNumLevels> compaction_stats{};
  uint64_t memtable_bytes = 0;
  uint64_t immutable_memtable_bytes = 0;
  bool has_immutable_memtable = false;
  bool needs_compaction = false;
  int64_t max_next_level_overlapping_bytes = 0;
};

struct LsmQueryEstimate {
  int levels_checked = 0;
  int candidate_sstables = 0;
  int range_overlap_sstables = 0;
  int estimated_iterator_count = 0;
  int estimated_iterator_merge_fan_in = 0;
  int l0_overlap_degree = 0;
  uint64_t candidate_bytes = 0;
  std::array<int, config::kNumLevels> candidate_sstables_per_level{};
};

void ExportLsmState(DB* db, LsmStateExport* out);
LsmQueryEstimate EstimateLsmQuery(DB* db, const Slice& start_key,
                                  const Slice& end_key);

}  // namespace leveldb

#endif  // STORAGE_LEVELDB_DB_LSM_EXPORT_H_
