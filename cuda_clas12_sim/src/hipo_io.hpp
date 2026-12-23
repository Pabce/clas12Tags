#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <atomic>
#include <algorithm>
#include "writer.h"
#include "dictionary.h"
#include "bank.h"
#include "event.h"
#include "recordbuilder.h"
#include "../include/clas12_sim_gpu_api.h"

namespace clas12sim {

inline const char* skip_ws(const char* p, const char* end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) ++p;
    return p;
}

inline int parse_int_fast(const char*& p, const char* end, bool& ok) {
    p = skip_ws(p, end);
    if (p >= end || *p == '\n') { ok = false; return 0; }
    char* np = nullptr;
    long v = std::strtol(p, &np, 10);
    if (np == p) { ok = false; return 0; }
    p = np;
    return (int)v;
}

inline float parse_float_fast(const char*& p, const char* end, bool& ok) {
    p = skip_ws(p, end);
    if (p >= end || *p == '\n') { ok = false; return 0.0f; }
    char* np = nullptr;
    float v = std::strtof(p, &np);
    if (np == p) { ok = false; return 0.0f; }
    p = np;
    return v;
}

inline std::vector<LundEvent> read_lund_file_fast(const std::string& path, int max_events) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Cannot open LUND file: " + path);
    std::fseek(fp, 0, SEEK_END);
    long sz = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    std::string buf(sz > 0 ? (size_t)sz : 0, '\0');
    if (sz > 0) {
        size_t rd = std::fread(&buf[0], 1, (size_t)sz, fp);
        buf.resize(rd);
    }
    std::fclose(fp);

    std::vector<LundEvent> events;
    if (max_events > 0) events.reserve(max_events);
    else events.reserve(4096);

    const char* cur = buf.data();
    const char* end = cur + buf.size();
    auto next_line = [&]() -> std::pair<const char*, const char*> {
        if (cur >= end) return {nullptr, nullptr};
        const char* ls = cur;
        const char* nl = (const char*)std::memchr(cur, '\n', (size_t)(end - cur));
        const char* le = nl ? nl : end;
        cur = nl ? (nl + 1) : end;
        return {ls, le};
    };

    while (cur < end) {
        if (max_events > 0 && (int)events.size() >= max_events) break;
        auto [ls, le] = next_line();
        if (!ls) break;
        const char* p = ls;
        bool ok = true;
        LundEvent ev{};
        ev.npart     = parse_int_fast(p, le, ok);
        ev.atarget   = parse_int_fast(p, le, ok);
        ev.ztarget   = parse_int_fast(p, le, ok);
        ev.ptarget   = parse_float_fast(p, le, ok);
        ev.pbeam     = parse_float_fast(p, le, ok);
        ev.btype     = parse_int_fast(p, le, ok);
        ev.ebeam     = parse_float_fast(p, le, ok);
        ev.targetid  = parse_int_fast(p, le, ok);
        ev.processid = parse_int_fast(p, le, ok);
        ev.weight    = parse_float_fast(p, le, ok);
        if (!ok || ev.npart <= 0) continue;

        ev.parts.reserve(ev.npart);
        for (int i = 0; i < ev.npart; ++i) {
            auto [pls, ple] = next_line();
            if (!pls) break;
            const char* pp = pls;
            bool pok = true;
            LundParticle lp{};
            lp.index    = parse_int_fast(pp, ple, pok);
            lp.lifetime = parse_float_fast(pp, ple, pok);
            lp.type     = parse_int_fast(pp, ple, pok);
            lp.pid      = parse_int_fast(pp, ple, pok);
            lp.parent   = parse_int_fast(pp, ple, pok);
            lp.daughter = parse_int_fast(pp, ple, pok);
            lp.px       = parse_float_fast(pp, ple, pok);
            lp.py       = parse_float_fast(pp, ple, pok);
            lp.pz       = parse_float_fast(pp, ple, pok);
            lp.energy   = parse_float_fast(pp, ple, pok);
            lp.mass     = parse_float_fast(pp, ple, pok);
            lp.vx       = parse_float_fast(pp, ple, pok);
            lp.vy       = parse_float_fast(pp, ple, pok);
            lp.vz       = parse_float_fast(pp, ple, pok);
            if (pok) ev.parts.push_back(lp);
        }
        events.push_back(std::move(ev));
    }
    return events;
}

// =========================================================================
// Blazing Multi-Threaded Zero-Copy-Columnar HIPO4 LZ4 Writer (v1.0)
//   - Direct SoA memcpy into columnar hipo::bank buffers (zero string lookups)
//   - Per-thread reusable hipo::bank & hipo::event (zero per-event malloc)
//   - Parallel event packing & parallel hipo::recordbuilder::build() (LZ4)
//   - 100% spec-compliant HIPO4 file header, dictionary, records & file::index
// =========================================================================
struct ParallelMchipoWriter {
    std::ofstream out;
    std::vector<char> io_buf;
    hipo::dictionary dict;
    std::vector<hipo::recordInfo_t> recordInfos;

    hipo::schema sRunConfig, sRunRF, sMcEvent, sMcLund, sMcPart, sMcTrue;
    hipo::schema sDcTdc, sFtofAdc, sFtofTdc, sEcalAdc, sEcalTdc;
    hipo::schema sHtccAdc, sHtccTdc, sBstAdc, sBmtAdc;
    hipo::schema sCtofAdc, sCtofTdc, sCndAdc, sCndTdc;

    // Fast direct-memcpy helper into hipo::bank columnar SoA data section (dataOffset = 8)
    static inline char* bank_data_ptr(hipo::bank& b) {
        return const_cast<char*>(b.getAddress()) + 8;
    }

    template <typename T>
    static inline void copy_col(hipo::bank& b, int col, int rows, const T* src) {
        int off = b.getSchema().getOffset(col, 0, rows);
        std::memcpy(bank_data_ptr(b) + off, src, (size_t)rows * sizeof(T));
    }

    void initSchemas() {
        sRunConfig = hipo::schema("RUN::config", 10000, 11);
        sRunConfig.parse("run/I,event/I,unixtime/I,trigger/L,timestamp/L,type/B,mode/B,torus/F,solenoid/F");
        sRunRF = hipo::schema("RUN::rf", 10000, 12);
        sRunRF.parse("id/S,time/F");
        sMcEvent = hipo::schema("MC::Event", 40, 1);
        sMcEvent.parse("npart/S,atarget/S,ztarget/S,ptarget/F,pbeam/F,btype/I,ebeam/F,targetid/I,processid/I,weight/F");
        sMcLund = hipo::schema("MC::Lund", 40, 3);
        sMcLund.parse("index/B,lifetime/F,type/B,pid/I,parent/B,daughter/B,px/F,py/F,pz/F,energy/F,mass/F,vx/F,vy/F,vz/F");
        sMcPart = hipo::schema("MC::Particle", 40, 2);
        sMcPart.parse("pid/I,px/F,py/F,pz/F,vx/F,vy/F,vz/F,vt/F");
        sMcTrue = hipo::schema("MC::True", 40, 4);
        sMcTrue.parse("detector/B,pid/I,mpid/I,tid/I,mtid/I,otid/I,trackE/F,totEdep/F,avgX/F,avgY/F,avgZ/F,avgLx/F,avgLy/F,avgLz/F,px/F,py/F,pz/F,vx/F,vy/F,vz/F,mvx/F,mvy/F,mvz/F,avgT/F,nsteps/I,procID/I,hitn/I");

        sDcTdc   = hipo::schema("DC::tdc", 20600, 12);   sDcTdc.parse("sector/B,layer/B,component/S,order/B,TDC/I");
        sFtofAdc = hipo::schema("FTOF::adc", 21200, 11); sFtofAdc.parse("sector/B,layer/B,component/S,order/B,ADC/I,time/F,ped/S");
        sFtofTdc = hipo::schema("FTOF::tdc", 21200, 12); sFtofTdc.parse("sector/B,layer/B,component/S,order/B,TDC/I");
        sEcalAdc = hipo::schema("ECAL::adc", 20700, 11); sEcalAdc.parse("sector/B,layer/B,component/S,order/B,ADC/I,time/F,ped/S");
        sEcalTdc = hipo::schema("ECAL::tdc", 20700, 12); sEcalTdc.parse("sector/B,layer/B,component/S,order/B,TDC/I");
        sHtccAdc = hipo::schema("HTCC::adc", 21500, 11); sHtccAdc.parse("sector/B,layer/B,component/S,order/B,ADC/I,time/F,ped/S");
        sHtccTdc = hipo::schema("HTCC::tdc", 21500, 12); sHtccTdc.parse("sector/B,layer/B,component/S,order/B,TDC/I");
        sBstAdc  = hipo::schema("BST::adc", 20200, 11);  sBstAdc.parse("sector/B,layer/B,component/S,order/B,ADC/I,time/F,ped/S,timestamp/L");
        sBmtAdc  = hipo::schema("BMT::adc", 20100, 11);  sBmtAdc.parse("sector/B,layer/B,component/S,order/B,ADC/I,time/F,ped/S,integral/I,timestamp/L");
        sCtofAdc = hipo::schema("CTOF::adc", 20400, 11); sCtofAdc.parse("sector/B,layer/B,component/S,order/B,ADC/I,time/F,ped/S");
        sCtofTdc = hipo::schema("CTOF::tdc", 20400, 12); sCtofTdc.parse("sector/B,layer/B,component/S,order/B,TDC/I");
        sCndAdc  = hipo::schema("CND::adc", 20300, 11);  sCndAdc.parse("sector/B,layer/B,component/S,order/B,ADC/I,time/F,ped/S");
        sCndTdc  = hipo::schema("CND::tdc", 20300, 12);  sCndTdc.parse("sector/B,layer/B,component/S,order/B,TDC/I");

        for (auto* s : {&sRunConfig, &sRunRF, &sMcEvent, &sMcLund, &sMcPart, &sMcTrue,
                        &sDcTdc, &sFtofAdc, &sFtofTdc, &sEcalAdc, &sEcalTdc,
                        &sHtccAdc, &sHtccTdc, &sBstAdc, &sBmtAdc,
                        &sCtofAdc, &sCtofTdc, &sCndAdc, &sCndTdc}) {
            dict.addSchema(*s);
        }
    }

    void open(const std::string& outPath) {
        initSchemas();
        io_buf.resize(4 * 1024 * 1024);
        out.rdbuf()->pubsetbuf(io_buf.data(), (std::streamsize)io_buf.size());
        out.open(outPath, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("Cannot open output HIPO4 file: " + outPath);

        // Build dictionary record identical to hipo::writer::open
        hipo::recordbuilder builder;
        hipo::event schemaEvent;
        std::vector<std::string> schemaList = dict.getSchemaList();
        for (size_t i = 0; i < schemaList.size(); ++i) {
            std::string schemaString = dict.getSchema(schemaList[i].c_str()).getSchemaString();
            std::string schemaStringJson = dict.getSchema(schemaList[i].c_str()).getSchemaStringJson();
            schemaEvent.reset();
            hipo::structure schemaNode(120, 2, schemaString);
            hipo::structure schemaNodeJson(120, 1, schemaStringJson);
            schemaEvent.addStructure(schemaNodeJson);
            schemaEvent.addStructure(schemaNode);
            builder.addEvent(schemaEvent);
        }
        builder.build();
        int dictionarySize = builder.getRecordSize();

        hipo::hipoFileHeader_t header{};
        header.uniqueid         = 0x4F504948;
        header.filenumber       = 1;
        header.headerLength     = 14;
        header.recordCount      = 0;
        header.indexArrayLength = 0;
        header.bitInfoVersion   = (0x000000FF & 6);
        header.userHeaderLength = dictionarySize;
        header.magicNumber      = 0xc0da0100;
        header.userRegister     = 0;
        header.trailerPosition  = 0;
        header.userIntegerOne   = 0;
        header.userIntegerTwo   = 0;

        out.write(reinterpret_cast<const char*>(&header), sizeof(header));
        out.write(reinterpret_cast<const char*>(&builder.getRecordBuffer()[0]), dictionarySize);
        recordInfos.clear();
    }

    struct BuiltRecord {
        std::vector<char> bytes;
        int entries = 0;
        long u1 = 0, u2 = 0;
    };

    void writePrebuiltRecord(const BuiltRecord& rec) {
        if (rec.entries <= 0) return;
        hipo::recordInfo_t info{};
        info.recordPosition = (long)out.tellp();
        info.recordEntries  = rec.entries;
        info.recordLength   = (int)rec.bytes.size();
        info.userWordOne    = rec.u1;
        info.userWordTwo    = rec.u2;
        out.write(rec.bytes.data(), (std::streamsize)rec.bytes.size());
        recordInfos.push_back(info);
    }

    // Build compressed HIPO4 records for [0, n_events) in parallel across n_threads
    // and return them in exact event order (or write immediately).
    void buildChunkRecords(
        const LundEvent* lunds,
        int n_events,
        const HostEventBatch& hb,
        int event_id_offset,
        int n_threads,
        std::vector<BuiltRecord>& out_records,
        int mc_cap = 10) const
    {
        if (n_events <= 0) return;
        if (n_threads <= 0) n_threads = std::max(1, (int)std::thread::hardware_concurrency());
        n_threads = std::min(n_threads, std::max(1, (n_events + 63) / 64));

        // Chunk size ~250 events so each chunk produces ~1-2 MB LZ4-compressed record cleanly
        int chunk_ev = std::max(125, std::min(400, (n_events + n_threads * 2 - 1) / (n_threads * 2)));
        int n_chunks = (n_events + chunk_ev - 1) / chunk_ev;
        std::vector<std::vector<BuiltRecord>> chunk_recs(n_chunks);
        std::atomic<int> next_chunk{0};

        const auto& batch = hb.batch;

        auto worker = [&]() {
            hipo::event outEv(262144);
            hipo::recordbuilder rb;
            int rb_entries = 0;
            hipo::bank bCfg(sRunConfig, 1);
            hipo::bank bRf(sRunRF, 1);
            hipo::bank bMcEv(sMcEvent, 1);
            hipo::bank bLund(sMcLund, 16);
            hipo::bank bPart(sMcPart, 16);
            hipo::bank bTrue(sMcTrue, 512);
            hipo::bank bDc(sDcTdc, 256);
            hipo::bank bFtofA(sFtofAdc, 64), bFtofT(sFtofTdc, 64);
            hipo::bank bEcalA(sEcalAdc, 256), bEcalT(sEcalTdc, 256);
            hipo::bank bHtccA(sHtccAdc, 32), bHtccT(sHtccTdc, 32);
            hipo::bank bBst(sBstAdc, 128), bBmt(sBmtAdc, 256);
            hipo::bank bCtofA(sCtofAdc, 32), bCtofT(sCtofTdc, 32);
            hipo::bank bCndA(sCndAdc, 64), bCndT(sCndTdc, 64);

            auto flush_rb = [&](std::vector<BuiltRecord>& dst) {
                if (rb_entries <= 0) return;
                rb.build();
                BuiltRecord rec;
                int sz = rb.getRecordSize();
                rec.bytes.resize(sz);
                std::memcpy(rec.bytes.data(), rb.getRecordBuffer().data(), sz);
                rec.entries = rb.getEntries();
                rec.u1 = rb.getUserWordOne();
                rec.u2 = rb.getUserWordTwo();
                dst.push_back(std::move(rec));
                rb.reset(); rb_entries = 0;
                rb_entries = 0;
            };

            auto packAdcTdc = [&](hipo::bank& bA, hipo::bank& bT,
                                  const clas12gpu::BankADC& ba, const clas12gpu::BankTDC& bt, int e) {
                int base = ba.offsets[e], cnt = ba.offsets[e + 1] - base;
                if (cnt <= 0) return;
                bA.setRows(cnt);
                copy_col(bA, 0, cnt, ba.sector + base);
                copy_col(bA, 1, cnt, ba.layer + base);
                copy_col(bA, 2, cnt, ba.component + base);
                copy_col(bA, 3, cnt, ba.order + base);
                copy_col(bA, 4, cnt, ba.adc + base);
                copy_col(bA, 5, cnt, ba.time + base);
                copy_col(bA, 6, cnt, ba.ped + base);
                bT.setRows(cnt);
                copy_col(bT, 0, cnt, bt.sector + base);
                copy_col(bT, 1, cnt, bt.layer + base);
                copy_col(bT, 2, cnt, bt.component + base);
                copy_col(bT, 3, cnt, bt.order + base);
                copy_col(bT, 4, cnt, bt.tdc + base);
                outEv.addStructure(bA);
                outEv.addStructure(bT);
            };

            while (true) {
                int c = next_chunk.fetch_add(1, std::memory_order_relaxed);
                if (c >= n_chunks) break;
                int e0 = c * chunk_ev;
                int e1 = std::min(n_events, e0 + chunk_ev);
                auto& dst = chunk_recs[c];
                rb.reset();

                for (int e = e0; e < e1; ++e) {
                    outEv.reset();
                    const LundEvent& le = lunds[e];

                    // RUN::config (col indices: 0=run,1=event,2=unixtime,3=trigger,4=timestamp,5=type,6=mode,7=torus,8=solenoid)
                    bCfg.setRows(1);
                    bCfg.putInt(0, 0, batch.run[e]);
                    bCfg.putInt(1, 0, event_id_offset + e + 1);
                    bCfg.putInt(2, 0, 0);
                    bCfg.putLong(3, 0, 0);
                    bCfg.putLong(4, 0, 0);
                    bCfg.putByte(5, 0, 0);
                    bCfg.putByte(6, 0, 0);
                    bCfg.putFloat(7, 0, batch.torus_scale[e]);
                    bCfg.putFloat(8, 0, batch.solenoid_scale[e]);
                    outEv.addStructure(bCfg);

                    // RUN::rf (2 rows: id=1 & id=2, RG-M CCDB uses id=2!)
                    bRf.setRows(2);
                    bRf.putShort(0, 0, 1);
                    bRf.putFloat(1, 0, batch.rf_time[e]);
                    bRf.putShort(0, 1, 2);
                    bRf.putFloat(1, 1, batch.rf_time[e] + 40.08f);
                    outEv.addStructure(bRf);

                    // MC::Event
                    bMcEv.setRows(1);
                    bMcEv.putShort(0, 0, (int16_t)le.npart);
                    bMcEv.putShort(1, 0, (int16_t)le.atarget);
                    bMcEv.putShort(2, 0, (int16_t)le.ztarget);
                    bMcEv.putFloat(3, 0, le.ptarget);
                    bMcEv.putFloat(4, 0, le.pbeam);
                    bMcEv.putInt(5, 0, le.btype);
                    bMcEv.putFloat(6, 0, le.ebeam);
                    bMcEv.putInt(7, 0, le.targetid);
                    bMcEv.putInt(8, 0, le.processid);
                    bMcEv.putFloat(9, 0, le.weight);
                    outEv.addStructure(bMcEv);

                    // MC::Lund & MC::Particle
                    int n_all = (int)le.parts.size();
                    bLund.setRows(n_all);
                    int n_act = 0;
                    for (int i = 0; i < n_all; ++i) {
                        const auto& lp = le.parts[i];
                        bLund.putByte(0, i, (int8_t)lp.index);
                        bLund.putFloat(1, i, lp.lifetime);
                        bLund.putByte(2, i, (int8_t)lp.type);
                        bLund.putInt(3, i, lp.pid);
                        bLund.putByte(4, i, (int8_t)lp.parent);
                        bLund.putByte(5, i, (int8_t)lp.daughter);
                        bLund.putFloat(6, i, lp.px);
                        bLund.putFloat(7, i, lp.py);
                        bLund.putFloat(8, i, lp.pz);
                        bLund.putFloat(9, i, lp.energy);
                        bLund.putFloat(10, i, lp.mass);
                        bLund.putFloat(11, i, lp.vx);
                        bLund.putFloat(12, i, lp.vy);
                        bLund.putFloat(13, i, lp.vz);
                        if (lp.type == 1) ++n_act;
                    }
                    outEv.addStructure(bLund);

                    // GEMC NGENP cap: mc_cap > 0 caps at mc_cap (default 10), mc_cap <= 0 is uncapped!
                    int n_part_out = (mc_cap > 0) ? std::min(n_act, mc_cap) : n_act;
                    bPart.setRows(n_part_out);
                    int r_p = 0;
                    for (const auto& lp : le.parts) {
                        if (lp.type != 1) continue;
                        if (r_p >= n_part_out) break;
                        bPart.putInt(0, r_p, lp.pid);
                        bPart.putFloat(1, r_p, lp.px);
                        bPart.putFloat(2, r_p, lp.py);
                        bPart.putFloat(3, r_p, lp.pz);
                        bPart.putFloat(4, r_p, lp.vx);
                        bPart.putFloat(5, r_p, lp.vy);
                        bPart.putFloat(6, r_p, lp.vz);
                        bPart.putFloat(7, r_p, 0.0f);
                        ++r_p;
                    }
                    outEv.addStructure(bPart);

                    // MC::True directly from compacted TruthRowHost arrays (zero intermediate vector!)
                    if (hb.dc_true) {
                        struct DetSlice { int8_t det; int base; int cnt; const TruthRowHost* rows; };
                        DetSlice slices[8] = {
                            {1,  batch.bmt_adc.offsets[e],  batch.bmt_adc.offsets[e+1]  - batch.bmt_adc.offsets[e],  hb.bmt_true},
                            {2,  batch.bst_adc.offsets[e],  batch.bst_adc.offsets[e+1]  - batch.bst_adc.offsets[e],  hb.bst_true},
                            {3,  batch.cnd_adc.offsets[e],  batch.cnd_adc.offsets[e+1]  - batch.cnd_adc.offsets[e],  hb.cnd_true},
                            {4,  batch.ctof_adc.offsets[e], batch.ctof_adc.offsets[e+1] - batch.ctof_adc.offsets[e], hb.ctof_true},
                            {6,  batch.dc_tdc.offsets[e],   batch.dc_tdc.offsets[e+1]   - batch.dc_tdc.offsets[e],   hb.dc_true},
                            {7,  batch.ecal_adc.offsets[e], batch.ecal_adc.offsets[e+1] - batch.ecal_adc.offsets[e], hb.ecal_true},
                            {12, batch.ftof_adc.offsets[e], batch.ftof_adc.offsets[e+1] - batch.ftof_adc.offsets[e], hb.ftof_true},
                            {15, batch.htcc_adc.offsets[e], batch.htcc_adc.offsets[e+1] - batch.htcc_adc.offsets[e], hb.htcc_true},
                        };
                        int ntr = 0;
                        for (int d = 0; d < 8; ++d) if (slices[d].rows) ntr += slices[d].cnt;
                        if (ntr > 0) {
                            bTrue.setRows(ntr);
                            std::memset(bank_data_ptr(bTrue), 0, (size_t)bTrue.getSchema().getSizeForRows(ntr));
                            int row = 0;
                            for (int d = 0; d < 8; ++d) {
                                if (!slices[d].rows || slices[d].cnt <= 0) continue;
                                int8_t det = slices[d].det;
                                const TruthRowHost* trs = slices[d].rows + slices[d].base;
                                for (int k = 0; k < slices[d].cnt; ++k, ++row) {
                                    const TruthRowHost& trw = trs[k];
                                    int ot_max = (mc_cap > 0) ? mc_cap : std::max(1, n_part_out);
                                    int ot = (trw.otid >= 1 && trw.otid <= ot_max) ? trw.otid : 1;
                                    // Schema cols: 0=detector,1=pid,2=mpid,3=tid,4=mtid,5=otid,6=trackE,7=totEdep,
                                    // 8=avgX,9=avgY,10=avgZ,...,23=avgT,24=nsteps,25=procID,26=hitn
                                    bTrue.putByte(0, row, det);
                                    bTrue.putInt(1, row, trw.pid);
                                    bTrue.putInt(3, row, ot);
                                    bTrue.putInt(5, row, ot);
                                    bTrue.putFloat(7, row, trw.edep);
                                    bTrue.putFloat(8, row, trw.x * 10.0f);
                                    bTrue.putFloat(9, row, trw.y * 10.0f);
                                    bTrue.putFloat(10, row, trw.z * 10.0f);
                                    bTrue.putFloat(23, row, trw.t);
                                    bTrue.putInt(24, row, 1);
                                    bTrue.putInt(26, row, k + 1);
                                }
                            }
                            outEv.addStructure(bTrue);
                        }
                    }

                    // DC::tdc (direct SoA memcpy!)
                    {
                        int base = batch.dc_tdc.offsets[e], cnt = batch.dc_tdc.offsets[e+1] - base;
                        if (cnt > 0) {
                            bDc.setRows(cnt);
                            copy_col(bDc, 0, cnt, batch.dc_tdc.sector + base);
                            copy_col(bDc, 1, cnt, batch.dc_tdc.layer + base);
                            copy_col(bDc, 2, cnt, batch.dc_tdc.component + base);
                            copy_col(bDc, 3, cnt, batch.dc_tdc.order + base);
                            copy_col(bDc, 4, cnt, batch.dc_tdc.tdc + base);
                            outEv.addStructure(bDc);
                        }
                    }

                    // Paired ADC+TDC banks (direct SoA memcpy!)
                    packAdcTdc(bFtofA, bFtofT, batch.ftof_adc, batch.ftof_tdc, e);
                    packAdcTdc(bEcalA, bEcalT, batch.ecal_adc, batch.ecal_tdc, e);
                    packAdcTdc(bHtccA, bHtccT, batch.htcc_adc, batch.htcc_tdc, e);
                    packAdcTdc(bCtofA, bCtofT, batch.ctof_adc, batch.ctof_tdc, e);
                    packAdcTdc(bCndA,  bCndT,  batch.cnd_adc,  batch.cnd_tdc,  e);

                    // BST::adc
                    {
                        int base = batch.bst_adc.offsets[e], cnt = batch.bst_adc.offsets[e+1] - base;
                        if (cnt > 0) {
                            bBst.setRows(cnt);
                            copy_col(bBst, 0, cnt, batch.bst_adc.sector + base);
                            copy_col(bBst, 1, cnt, batch.bst_adc.layer + base);
                            copy_col(bBst, 2, cnt, batch.bst_adc.component + base);
                            copy_col(bBst, 3, cnt, batch.bst_adc.order + base);
                            copy_col(bBst, 4, cnt, batch.bst_adc.adc + base);
                            copy_col(bBst, 5, cnt, batch.bst_adc.time + base);
                            copy_col(bBst, 6, cnt, batch.bst_adc.ped + base);
                            copy_col(bBst, 7, cnt, batch.bst_adc.timestamp + base);
                            outEv.addStructure(bBst);
                        }
                    }

                    // BMT::adc
                    {
                        int base = batch.bmt_adc.offsets[e], cnt = batch.bmt_adc.offsets[e+1] - base;
                        if (cnt > 0) {
                            bBmt.setRows(cnt);
                            copy_col(bBmt, 0, cnt, batch.bmt_adc.sector + base);
                            copy_col(bBmt, 1, cnt, batch.bmt_adc.layer + base);
                            copy_col(bBmt, 2, cnt, batch.bmt_adc.component + base);
                            copy_col(bBmt, 3, cnt, batch.bmt_adc.order + base);
                            copy_col(bBmt, 4, cnt, batch.bmt_adc.adc + base);
                            copy_col(bBmt, 5, cnt, batch.bmt_adc.time + base);
                            copy_col(bBmt, 6, cnt, batch.bmt_adc.ped + base);
                            copy_col(bBmt, 7, cnt, batch.bmt_adc.integral + base);
                            copy_col(bBmt, 8, cnt, batch.bmt_adc.timestamp + base);
                            outEv.addStructure(bBmt);
                        }
                    }

                    if (!rb.addEvent(outEv)) {
                        flush_rb(dst);
                        rb.addEvent(outEv);
                    }
                    rb_entries++;
                }
                flush_rb(dst);
            }
        };

        if (n_threads == 1) {
            worker();
        } else {
            std::vector<std::thread> threads;
            threads.reserve(n_threads);
            for (int t = 0; t < n_threads; ++t) threads.emplace_back(worker);
            for (auto& th : threads) th.join();
        }

        for (int c = 0; c < n_chunks; ++c) {
            for (auto& rec : chunk_recs[c]) out_records.push_back(std::move(rec));
        }
    }

    void writeBatchParallel(
        const LundEvent* lunds,
        int n_events,
        const HostEventBatch& hb,
        int event_id_offset = 0,
        int n_threads = 0,
        int mc_cap = 10)
    {
        std::vector<BuiltRecord> recs;
        buildChunkRecords(lunds, n_events, hb, event_id_offset, n_threads, recs, mc_cap);
        for (const auto& rec : recs) writePrebuiltRecord(rec);
    }

    void close() {
        hipo::schema indexSchema("file::index", 32111, 1);
        indexSchema.parse("position/L,length/I,entries/I,userWordOne/L,userWordTwo/L");
        int nEntries = (int)recordInfos.size();
        long indexPosition = (long)out.tellp();
        hipo::bank indexBank(indexSchema, nEntries);
        for (int i = 0; i < nEntries; ++i) {
            indexBank.putLong(0, i, recordInfos[i].recordPosition);
            indexBank.putInt(1, i, recordInfos[i].recordLength);
            indexBank.putInt(2, i, recordInfos[i].recordEntries);
            indexBank.putLong(3, i, recordInfos[i].userWordOne);
            indexBank.putLong(4, i, recordInfos[i].userWordTwo);
        }
        hipo::event indexEvent(32 * nEntries + 1024);
        indexEvent.addStructure(indexBank);
        hipo::recordbuilder rb;
        rb.addEvent(indexEvent);
        rb.build();
        out.write(reinterpret_cast<const char*>(&rb.getRecordBuffer()[0]), rb.getRecordSize());
        out.seekp(40);
        out.write(reinterpret_cast<const char*>(&indexPosition), 8);
        out.close();
        recordInfos.clear();
    }
};

} // namespace clas12sim
