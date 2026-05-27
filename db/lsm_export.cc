// Copyright 2026 The LevelDB Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file. See the AUTHORS file for names of contributors.

#include "db/lsm_export.h"

#include "db/db_impl.h"

namespace leveldb {

void ExportLsmState(DB* db, LsmStateExport* out) {
  static_cast<DBImpl*>(db)->ExportLsmState(out);
}

LsmQueryEstimate EstimateLsmQuery(DB* db, const Slice& start_key,
                                  const Slice& end_key) {
  return static_cast<DBImpl*>(db)->EstimateLsmQuery(start_key, end_key);
}

}  // namespace leveldb
