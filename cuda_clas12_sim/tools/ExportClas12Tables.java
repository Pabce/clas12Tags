import java.io.*;
import java.nio.*;
import java.nio.file.*;
import java.util.*;
import org.jlab.detector.base.DetectorType;
import org.jlab.detector.base.GeometryFactory;
import org.jlab.detector.calib.utils.DatabaseConstantProvider;
import org.jlab.detector.geant4.v2.*;
import org.jlab.detector.volume.*;
import org.jlab.geom.base.ConstantProvider;
import org.jlab.geometry.prim.Line3d;
import org.jlab.geom.prim.Plane3D;
import org.jlab.geom.prim.Point3D;
import org.jlab.geom.prim.Vector3D;
import eu.mihosoft.vrl.v3d.Vector3d;

public class ExportClas12Tables {
    static class BinWriter {
        ByteArrayOutputStream baos = new ByteArrayOutputStream(16 * 1024 * 1024);
        ByteBuffer tmp = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
        void putInt(int v) { tmp.clear(); tmp.putInt(v); baos.write(tmp.array(), 0, 4); }
        void putFloat(double v) { tmp.clear(); tmp.putFloat((float)v); baos.write(tmp.array(), 0, 4); }
        void putFloat3(double x, double y, double z) { putFloat(x); putFloat(y); putFloat(z); }
        void writeTo(String path) throws Exception {
            try (FileOutputStream fos = new FileOutputStream(path)) {
                baos.writeTo(fos);
            }
            System.out.printf("Wrote %s (%d bytes)%n", path, baos.size());
        }
    }

    static double[] norm(double x, double y, double z) {
        double m = Math.sqrt(x*x + y*y + z*z);
        if (m < 1e-12) return new double[]{0, 0, 1};
        return new double[]{x/m, y/m, z/m};
    }
    static double[] cross(double[] a, double[] b) {
        return new double[]{a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
    }
    static double dot(double[] a, double[] b) {
        return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
    }

    static double getD(DatabaseConstantProvider cp, String col, int row, double def) {
        try {
            if (cp.hasConstant(col) && row < cp.length(col)) return cp.getDouble(col, row);
        } catch (Exception e) {}
        return def;
    }
    static int getI(DatabaseConstantProvider cp, String col, int row, int def) {
        try {
            if (cp.hasConstant(col) && row < cp.length(col)) return cp.getInteger(col, row);
        } catch (Exception e) {}
        return def;
    }

    public static void main(String[] args) throws Exception {
        String expDir = args[0];
        String outPath = args[1];
        int run = 11;
        String var = "rgm_fall2021_mc";
        String ts = "07/30/2026-12:00:00";

        DatabaseConstantProvider cp = new DatabaseConstantProvider(run, var, ts);
        String[] tables = {
            "/calibration/dc/signal_generation/inefficiency",
            "/calibration/dc/signal_generation/doca_smearing",
            "/calibration/dc/time_to_distance/t2d_pressure",
            "/calibration/dc/time_to_distance/ref_pressure",
            "/hall/weather/pressure",
            "/calibration/dc/time_corrections/T0Corrections",
            "/calibration/dc/tracking/wire_status",
            "/geometry/dc/superlayer",
            "/calibration/ftof/attenuation",
            "/calibration/ftof/effective_velocity",
            "/calibration/ftof/status",
            "/calibration/ftof/gain_balance",
            "/calibration/ftof/time_walk",
            "/calibration/ftof/time_offsets",
            "/calibration/ftof/tdc_conv",
            "/calibration/ftof/fadc_offset",
            "/calibration/ftof/tres",
            "/calibration/ec/gain",
            "/calibration/ec/attenuation",
            "/calibration/ec/timing",
            "/calibration/ec/tdc_global_offset",
            "/calibration/ec/effective_velocity",
            "/calibration/ec/status",
            "/calibration/htcc/gain",
            "/calibration/htcc/mc_gain",
            "/calibration/htcc/mc_smear",
            "/calibration/htcc/time",
            "/calibration/htcc/status",
            "/calibration/ctof/attenuation",
            "/calibration/ctof/effective_velocity",
            "/calibration/ctof/time_offsets",
            "/calibration/ctof/tdc_conv",
            "/calibration/ctof/fadc_offset",
            "/calibration/ctof/gain_balance",
            "/calibration/ctof/tres",
            "/calibration/ctof/status",
            "/calibration/cnd/Attenuation",
            "/calibration/cnd/EffV",
            "/calibration/cnd/Energy",
            "/calibration/cnd/UturnEloss",
            "/calibration/cnd/UturnTloss",
            "/calibration/cnd/TimeOffsets_LR",
            "/calibration/cnd/TimeOffsets_layer",
            "/calibration/cnd/TDC_conv",
            "/calibration/cnd/Status_LR",
            "/calibration/eb/rf/config",
            "/calibration/eb/rf/offset",
            "/geometry/cvt/mvt/bmt_layer_noshim",
            "/geometry/cvt/mvt/bmt_strip_L1",
            "/geometry/cvt/mvt/bmt_strip_L2",
            "/geometry/cvt/mvt/bmt_strip_L3",
            "/geometry/cvt/mvt/bmt_strip_L4",
            "/geometry/cvt/mvt/bmt_strip_L5",
            "/geometry/cvt/mvt/bmt_strip_L6",
            "/geometry/ctof/ctof"
        };
        for (String t : tables) {
            try { cp.loadTable(t); } catch (Exception e) { System.err.println("WARN load " + t + ": " + e); }
        }

        BinWriter w = new BinWriter();
        w.putInt(0x43313247); // magic
        w.putInt(2);          // version

        // ===================== 1. DC GEOMETRY & CALIBRATION =====================
        ConstantProvider dcCp = GeometryFactory.getConstants(DetectorType.DC, run, var);
        DCGeant4Factory dc = new DCGeant4Factory(dcCp, DCGeant4Factory.MINISTAGGERON, DCGeant4Factory.ENDPLATESBOWOFF);

        // Preload T0Corrections (indexed by sector, sl, slot, cable -> 6*6*7*6 = 1512)
        double[][][][] t0Map = new double[6][6][7][6];
        {
            String p = "/calibration/dc/time_corrections/T0Corrections";
            int n = cp.length(p + "/Sector");
            for (int r = 0; r < n; r++) {
                int s = cp.getInteger(p + "/Sector", r) - 1;
                int sl = cp.getInteger(p + "/Superlayer", r) - 1;
                int slot = cp.getInteger(p + "/Slot", r) - 1;
                int cab = cp.getInteger(p + "/Cable", r) - 1;
                if (s>=0 && s<6 && sl>=0 && sl<6 && slot>=0 && slot<7 && cab>=0 && cab<6)
                    t0Map[s][sl][slot][cab] = cp.getDouble(p + "/T0Correction", r);
            }
        }
        int[][][] dcStatus = new int[6][36][112];
        {
            String p = "/calibration/dc/tracking/wire_status";
            if (cp.hasConstant(p + "/sector")) {
                int n = cp.length(p + "/sector");
                for (int r = 0; r < n; r++) {
                    int s = cp.getInteger(p + "/sector", r) - 1;
                    int l = cp.getInteger(p + "/layer", r) - 1;
                    int c = cp.getInteger(p + "/component", r) - 1;
                    if (s>=0 && s<6 && l>=0 && l<36 && c>=0 && c<112)
                        dcStatus[s][l][c] = cp.getInteger(p + "/status", r);
                }
            }
        }

        // Write DCPlane[6][36]
        double[][][][] dcLeft = new double[6][36][112][3];
        double[][][][] dcRight = new double[6][36][112][3];
        for (int s = 0; s < 6; s++) {
            for (int lay = 0; lay < 36; lay++) {
                int sl = lay / 6, li = lay % 6;
                for (int wir = 0; wir < 112; wir++) {
                    Vector3d vl = dc.getWireLeftend(s, sl, li, wir);
                    Vector3d vr = dc.getWireRightend(s, sl, li, wir);
                    double c25 = Math.cos(Math.toRadians(25.0)), s25 = Math.sin(Math.toRadians(25.0));
                    double cs  = Math.cos(Math.toRadians(60.0 * s)), ss = Math.sin(Math.toRadians(60.0 * s));
                    // RotateY(+25 deg): x1 = x*c25 + z*s25, y1 = y, z1 = -x*s25 + z*c25
                    double lx1 = vl.x*c25 + vl.z*s25, ly1 = vl.y, lz1 = -vl.x*s25 + vl.z*c25;
                    double rx1 = vr.x*c25 + vr.z*s25, ry1 = vr.y, rz1 = -vr.x*s25 + vr.z*c25;
                    // RotateZ(+60*s deg)
                    dcLeft[s][lay][wir]  = new double[]{lx1*cs - ly1*ss, lx1*ss + ly1*cs, lz1};
                    dcRight[s][lay][wir] = new double[]{rx1*cs - ry1*ss, rx1*ss + ry1*cs, rz1};
                }
                double[] m0 = {0.5*(dcLeft[s][lay][0][0]+dcRight[s][lay][0][0]),
                               0.5*(dcLeft[s][lay][0][1]+dcRight[s][lay][0][1]),
                               0.5*(dcLeft[s][lay][0][2]+dcRight[s][lay][0][2])};
                double[] m111 = {0.5*(dcLeft[s][lay][111][0]+dcRight[s][lay][111][0]),
                                 0.5*(dcLeft[s][lay][111][1]+dcRight[s][lay][111][1]),
                                 0.5*(dcLeft[s][lay][111][2]+dcRight[s][lay][111][2])};
                double[] v_ax = norm(dcRight[s][lay][55][0]-dcLeft[s][lay][55][0],
                                     dcRight[s][lay][55][1]-dcLeft[s][lay][55][1],
                                     dcRight[s][lay][55][2]-dcLeft[s][lay][55][2]);
                double[] d_raw = {m111[0]-m0[0], m111[1]-m0[1], m111[2]-m0[2]};
                double proj = dot(d_raw, v_ax);
                double[] u_raw = {d_raw[0]-proj*v_ax[0], d_raw[1]-proj*v_ax[1], d_raw[2]-proj*v_ax[2]};
                double u_span = Math.sqrt(dot(u_raw, u_raw));
                double[] u_ax = norm(u_raw[0], u_raw[1], u_raw[2]);
                double[] n_ax = norm(cross(u_ax, v_ax)[0], cross(u_ax, v_ax)[1], cross(u_ax, v_ax)[2]);
                // Orient normal downstream (+z component > 0)
                if (n_ax[2] < 0) { n_ax[0]=-n_ax[0]; n_ax[1]=-n_ax[1]; n_ax[2]=-n_ax[2]; }
                w.putFloat3(m0[0], m0[1], m0[2]);
                w.putFloat3(n_ax[0], n_ax[1], n_ax[2]);
                w.putFloat3(u_ax[0], u_ax[1], u_ax[2]);
                w.putFloat3(v_ax[0], v_ax[1], v_ax[2]);
                w.putFloat(0.0);              // u0
                w.putFloat(u_span / 111.0);   // du
                w.putFloat(dc.getCellSize(sl)); // cell_size
                w.putFloat(0.0);
            }
        }
        // Write DCWire[6][36][112]
        for (int s = 0; s < 6; s++) {
            for (int lay = 0; lay < 36; lay++) {
                int sl = lay / 6, li = lay % 6;
                for (int wir = 0; wir < 112; wir++) {
                    // GEMC T0 mapping: slot = wir/16 (0..6), cable = li (0..5) -> wait check dc_hitprocess get_T0!
                    // In dc_hitprocess.h: get_T0(sec, sl, lay, wire): slot = wire/16 (0..6), cable = lay/2 or similar; wait: let's check both
                    int[][] cableID = {
                        {1,1,1,2,2,3,3,3,4,4,4,5,5,6,6,6},
                        {1,1,1,2,2,2,3,3,4,4,4,5,5,5,6,6},
                        {1,1,2,2,2,3,3,3,4,4,5,5,5,6,6,6},
                        {1,1,1,2,2,2,3,3,4,4,4,5,5,5,6,6},
                        {1,1,2,2,2,3,3,3,4,4,5,5,5,6,6,6},
                        {1,1,1,2,2,3,3,3,4,4,4,5,5,6,6,6}
                    };
                    int slot = wir / 16; // 0..6
                    int cab = cableID[li][wir % 16] - 1; // 0..5
                    double t0 = t0Map[s][sl][slot][cab];
                    w.putFloat3(dcLeft[s][lay][wir][0], dcLeft[s][lay][wir][1], dcLeft[s][lay][wir][2]);
                    w.putFloat3(dcRight[s][lay][wir][0], dcRight[s][lay][wir][1], dcRight[s][lay][wir][2]);
                    w.putFloat(t0);
                    w.putInt(dcStatus[s][lay][wir]);
                }
            }
        }
        // Write DCSuperlayerCalib[6][6]
        double refP = getD(cp, "/calibration/dc/time_to_distance/ref_pressure/pressure", 0, 1013.25);
        double curP = getD(cp, "/hall/weather/pressure/value", 3, refP);
        double dp = curP - refP;
        double[] dLayerSL = new double[6];
        for (int sl = 0; sl < 6; sl++) {
            double wpdist = getD(cp, "/geometry/dc/superlayer/wpdist", sl, 0.4);
            dLayerSL[sl] = wpdist; // in cm
        }
        // Build maps by (s, sl)
        double[][] v0=new double[6][6], vmid=new double[6][6], tmax=new double[6][6];
        double[][] dbf=new double[6][6], b1=new double[6][6], b2=new double[6][6], b3=new double[6][6], b4=new double[6][6], RR=new double[6][6];
        double[][] iSc=new double[6][6], p1=new double[6][6], p2=new double[6][6], p3=new double[6][6], p4=new double[6][6];
        double[][] s0=new double[6][6], s1=new double[6][6], s2=new double[6][6], s3=new double[6][6], s4=new double[6][6];
        {
            String p = "/calibration/dc/time_to_distance/t2d_pressure";
            int n = cp.length(p + "/sector");
            for (int r = 0; r < n; r++) {
                int s = cp.getInteger(p+"/sector", r)-1, sl = cp.getInteger(p+"/superlayer", r)-1;
                if (s<0||s>=6||sl<0||sl>=6) continue;
                v0[s][sl]   = cp.getDouble(p+"/v0_a0", r) + cp.getDouble(p+"/v0_a1", r)*dp + cp.getDouble(p+"/v0_a2", r)*dp*dp;
                vmid[s][sl] = cp.getDouble(p+"/vmid_a0", r) + cp.getDouble(p+"/vmid_a1", r)*dp + cp.getDouble(p+"/vmid_a2", r)*dp*dp;
                tmax[s][sl] = cp.getDouble(p+"/tmax_a0", r) + cp.getDouble(p+"/tmax_a1", r)*dp + cp.getDouble(p+"/tmax_a2", r)*dp*dp;
                dbf[s][sl]  = cp.getDouble(p+"/delta_bfield_a0", r) + cp.getDouble(p+"/delta_bfield_a1", r)*dp + cp.getDouble(p+"/delta_bfield_a2", r)*dp*dp;
                b1[s][sl]   = cp.getDouble(p+"/b1_a0", r) + cp.getDouble(p+"/b1_a1", r)*dp + cp.getDouble(p+"/b1_a2", r)*dp*dp;
                b2[s][sl]   = cp.getDouble(p+"/b2_a0", r) + cp.getDouble(p+"/b2_a1", r)*dp + cp.getDouble(p+"/b2_a2", r)*dp*dp;
                b3[s][sl]   = cp.getDouble(p+"/b3_a0", r) + cp.getDouble(p+"/b3_a1", r)*dp + cp.getDouble(p+"/b3_a2", r)*dp*dp;
                b4[s][sl]   = cp.getDouble(p+"/b4_a0", r) + cp.getDouble(p+"/b4_a1", r)*dp + cp.getDouble(p+"/b4_a2", r)*dp*dp;
                RR[s][sl]   = cp.getDouble(p+"/c1_a0", r) + cp.getDouble(p+"/c1_a1", r)*dp;
            }
            p = "/calibration/dc/signal_generation/inefficiency";
            n = cp.length(p + "/sector");
            for (int r = 0; r < n; r++) {
                int s = cp.getInteger(p+"/sector", r)-1, sl = cp.getInteger(p+"/superlayer", r)-1;
                if (s<0||s>=6||sl<0||sl>=6) continue;
                iSc[s][sl] = cp.getDouble(p+"/scale", r);
                p1[s][sl]  = cp.getDouble(p+"/p1", r); p2[s][sl] = cp.getDouble(p+"/p2", r);
                p3[s][sl]  = cp.getDouble(p+"/p3", r); p4[s][sl] = cp.getDouble(p+"/p4", r);
            }
            p = "/calibration/dc/signal_generation/doca_smearing";
            n = cp.length(p + "/sector");
            for (int r = 0; r < n; r++) {
                int s = cp.getInteger(p+"/sector", r)-1, sl = cp.getInteger(p+"/superlayer", r)-1;
                if (s<0||s>=6||sl<0||sl>=6) continue;
                s0[s][sl] = cp.getDouble(p+"/scale", r);
                s1[s][sl] = cp.getDouble(p+"/p1", r); s2[s][sl] = cp.getDouble(p+"/p2", r);
                s3[s][sl] = cp.getDouble(p+"/p3", r); s4[s][sl] = cp.getDouble(p+"/p4", r);
            }
        }
        int[][] stbloc = new int[6][6];
        for (int s=0; s<6; s++) { stbloc[s][0]=1; stbloc[s][1]=-1; stbloc[s][2]=-1; stbloc[s][3]=-1; stbloc[s][4]=1; stbloc[s][5]=1; }
        stbloc[2][2]=1; stbloc[2][3]=1; stbloc[3][2]=1; stbloc[3][3]=1; stbloc[4][2]=1; stbloc[4][3]=1;

        for (int s = 0; s < 6; s++) {
            for (int sl = 0; sl < 6; sl++) {
                double dmax = 2.0 * dLayerSL[sl];
                w.putFloat(v0[s][sl]); w.putFloat(vmid[s][sl]); w.putFloat(tmax[s][sl]);
                w.putFloat(dbf[s][sl]); w.putFloat(b1[s][sl]); w.putFloat(b2[s][sl]); w.putFloat(b3[s][sl]); w.putFloat(b4[s][sl]);
                w.putFloat(RR[s][sl]);
                w.putFloat(iSc[s][sl]); w.putFloat(p1[s][sl]); w.putFloat(p2[s][sl]); w.putFloat(p3[s][sl]); w.putFloat(p4[s][sl]);
                w.putFloat(s0[s][sl]); w.putFloat(s1[s][sl]); w.putFloat(s2[s][sl]); w.putFloat(s3[s][sl]); w.putFloat(s4[s][sl]);
                w.putFloat(dmax); w.putFloat(dLayerSL[sl]);
                w.putFloat(20.0); // vprop cm/ns
                w.putInt(stbloc[s][sl]);
                w.putInt(0);
            }
        }
        System.out.printf("DC S1 SL1: v0=%.5f vmid=%.5f tmax=%.2f dmax=%.4f cell=%.4f dp=%.2f%n",
            v0[0][0], vmid[0][0], tmax[0][0], 2*dLayerSL[0], dc.getCellSize(0), dp);

        // ===================== 2. FTOF GEOMETRY & CALIBRATION =====================
        ConstantProvider ftofCp = GeometryFactory.getConstants(DetectorType.FTOF, run, var);
        FTOFGeant4Factory ftof = new FTOFGeant4Factory(ftofCp);
        int[] ftofNP = {23, 62, 5};
        double[] ftofDEMIP = {10.0, 12.0, 10.0};
        // Preload FTOF CCDB tables
        double[][][] fAttL=new double[6][3][62], fAttR=new double[6][3][62];
        double[][][] fVefL=new double[6][3][62], fVefR=new double[6][3][62];
        double[][][] fTlr=new double[6][3][62], fTrf=new double[6][3][62], fTp2p=new double[6][3][62];
        double[][][] fTwAL=new double[6][3][62], fTwBL=new double[6][3][62], fTwAR=new double[6][3][62], fTwBR=new double[6][3][62];
        double[][][] fTdcL=new double[6][3][62], fTdcR=new double[6][3][62];
        double[][][] fFadcL=new double[6][3][62], fFadcR=new double[6][3][62];
        double[][][] fMipL=new double[6][3][62], fMipR=new double[6][3][62];
        double[][][] fTres=new double[6][3][62];
        int[][][] fStatL=new int[6][3][62], fStatR=new int[6][3][62];
        // Initialize defaults
        for (int s=0;s<6;s++) for (int p=0;p<3;p++) for (int k=0;k<62;k++) {
            fAttL[s][p][k]=fAttR[s][p][k]=200; fVefL[s][p][k]=fVefR[s][p][k]=16;
            fTdcL[s][p][k]=fTdcR[s][p][k]=0.02345; fMipL[s][p][k]=fMipR[s][p][k]=800; fTres[s][p][k]=0.08;
        }
        {
            String t="/calibration/ftof/attenuation";
            for (int r=0; r<cp.length(t+"/sector"); r++) {
                int s=cp.getInteger(t+"/sector",r)-1, p=cp.getInteger(t+"/layer",r)-1, c=cp.getInteger(t+"/component",r)-1;
                if (s>=0&&s<6&&p>=0&&p<3&&c>=0&&c<62) { fAttL[s][p][c]=cp.getDouble(t+"/attlen_left",r); fAttR[s][p][c]=cp.getDouble(t+"/attlen_right",r); }
            }
            t="/calibration/ftof/effective_velocity";
            for (int r=0; r<cp.length(t+"/sector"); r++) {
                int s=cp.getInteger(t+"/sector",r)-1, p=cp.getInteger(t+"/layer",r)-1, c=cp.getInteger(t+"/component",r)-1;
                if (s>=0&&s<6&&p>=0&&p<3&&c>=0&&c<62) { fVefL[s][p][c]=cp.getDouble(t+"/veff_left",r); fVefR[s][p][c]=cp.getDouble(t+"/veff_right",r); }
            }
            t="/calibration/ftof/time_offsets";
            for (int r=0; r<cp.length(t+"/sector"); r++) {
                int s=cp.getInteger(t+"/sector",r)-1, p=cp.getInteger(t+"/layer",r)-1, c=cp.getInteger(t+"/component",r)-1;
                if (s>=0&&s<6&&p>=0&&p<3&&c>=0&&c<62) { fTlr[s][p][c]=cp.getDouble(t+"/left_right",r); fTrf[s][p][c]=cp.getDouble(t+"/rfpad",r); fTp2p[s][p][c]=cp.getDouble(t+"/paddle2paddle",r); }
            }
            t="/calibration/ftof/time_walk";
            for (int r=0; r<cp.length(t+"/sector"); r++) {
                int s=cp.getInteger(t+"/sector",r)-1, p=cp.getInteger(t+"/layer",r)-1, c=cp.getInteger(t+"/component",r)-1;
                if (s>=0&&s<6&&p>=0&&p<3&&c>=0&&c<62) { fTwAL[s][p][c]=cp.getDouble(t+"/tw0_left",r); fTwBL[s][p][c]=cp.getDouble(t+"/tw1_left",r); fTwAR[s][p][c]=cp.getDouble(t+"/tw0_right",r); fTwBR[s][p][c]=cp.getDouble(t+"/tw1_right",r); }
            }
            t="/calibration/ftof/tdc_conv";
            for (int r=0; r<cp.length(t+"/sector"); r++) {
                int s=cp.getInteger(t+"/sector",r)-1, p=cp.getInteger(t+"/layer",r)-1, c=cp.getInteger(t+"/component",r)-1;
                if (s>=0&&s<6&&p>=0&&p<3&&c>=0&&c<62) { fTdcL[s][p][c]=cp.getDouble(t+"/left",r); fTdcR[s][p][c]=cp.getDouble(t+"/right",r); }
            }
            t="/calibration/ftof/fadc_offset";
            for (int r=0; r<cp.length(t+"/sector"); r++) {
                int s=cp.getInteger(t+"/sector",r)-1, p=cp.getInteger(t+"/layer",r)-1, c=cp.getInteger(t+"/component",r)-1;
                if (s>=0&&s<6&&p>=0&&p<3&&c>=0&&c<62) { fFadcL[s][p][c]=cp.getDouble(t+"/left",r); fFadcR[s][p][c]=cp.getDouble(t+"/right",r); }
            }
            t="/calibration/ftof/gain_balance";
            for (int r=0; r<cp.length(t+"/sector"); r++) {
                int s=cp.getInteger(t+"/sector",r)-1, p=cp.getInteger(t+"/layer",r)-1, c=cp.getInteger(t+"/component",r)-1;
                if (s>=0&&s<6&&p>=0&&p<3&&c>=0&&c<62) { fMipL[s][p][c]=cp.getDouble(t+"/mipa_left",r); fMipR[s][p][c]=cp.getDouble(t+"/mipa_right",r); }
            }
            t="/calibration/ftof/tres";
            for (int r=0; r<cp.length(t+"/sector"); r++) {
                int s=cp.getInteger(t+"/sector",r)-1, p=cp.getInteger(t+"/layer",r)-1, c=cp.getInteger(t+"/component",r)-1;
                if (s>=0&&s<6&&p>=0&&p<3&&c>=0&&c<62) { fTres[s][p][c]=cp.getDouble(t+"/tres",r); }
            }
            t="/calibration/ftof/status";
            for (int r=0; r<cp.length(t+"/sector"); r++) {
                int s=cp.getInteger(t+"/sector",r)-1, p=cp.getInteger(t+"/layer",r)-1, c=cp.getInteger(t+"/component",r)-1;
                if (s>=0&&s<6&&p>=0&&p<3&&c>=0&&c<62) { fStatL[s][p][c]=cp.getInteger(t+"/stat_left",r); fStatR[s][p][c]=cp.getInteger(t+"/stat_right",r); }
            }
        }
        // Write FTOFPanelPlane[6][3]
        for (int s=0; s<6; s++) {
            for (int p=0; p<3; p++) {
                Plane3D mp = ftof.getMidPlane(s+1, p+1);
                Point3D o = mp.point();
                Vector3D n = mp.normal();
                G4Box b0 = ftof.getComponent(s+1, p+1, 1);
                Line3d lx = b0.getLineX();
                Line3d ly = b0.getLineY();
                double[] u = norm(lx.end().x - lx.origin().x, lx.end().y - lx.origin().y, lx.end().z - lx.origin().z);
                double[] v = norm(ly.end().x - ly.origin().x, ly.end().y - ly.origin().y, ly.end().z - ly.origin().z);
                double[] nv = norm(n.x(), n.y(), n.z());
                if (nv[2] < 0) { nv[0]=-nv[0]; nv[1]=-nv[1]; nv[2]=-nv[2]; }
                w.putFloat3(o.x(), o.y(), o.z());
                w.putFloat3(nv[0], nv[1], nv[2]);
                w.putFloat3(u[0], u[1], u[2]);
                w.putFloat3(v[0], v[1], v[2]);
                w.putInt(ftofNP[p]);
                w.putFloat(ftofDEMIP[p]);
                w.putFloat(ftof.getThickness(s+1, p+1, 1));
                w.putFloat(0.0);
            }
        }
        // Write FTOFPaddle[6][3][62]
        for (int s=0; s<6; s++) {
            for (int p=0; p<3; p++) {
                for (int k=0; k<62; k++) {
                    if (k < ftofNP[p]) {
                        G4Box b = ftof.getComponent(s+1, p+1, k+1);
                        Vector3d c = b.getGlobalPosition();
                        Line3d lx = b.getLineX(), ly = b.getLineY(), lz = b.getLineZ();
                        double[] ux = norm(lx.end().x-lx.origin().x, lx.end().y-lx.origin().y, lx.end().z-lx.origin().z);
                        double[] uy = norm(ly.end().x-ly.origin().x, ly.end().y-ly.origin().y, ly.end().z-ly.origin().z);
                        double[] uz = norm(lz.end().x-lz.origin().x, lz.end().y-lz.origin().y, lz.end().z-lz.origin().z);
                        w.putFloat3(c.x, c.y, c.z);
                        w.putFloat3(ux[0], ux[1], ux[2]);
                        w.putFloat3(uy[0], uy[1], uy[2]);
                        w.putFloat3(uz[0], uz[1], uz[2]);
                        w.putFloat(b.getXHalfLength());
                        w.putFloat(b.getYHalfLength());
                        w.putFloat(b.getZHalfLength());
                    } else {
                        for (int q=0; q<15; q++) w.putFloat(0.0);
                    }
                    w.putFloat(fAttL[s][p][k]); w.putFloat(fAttR[s][p][k]);
                    w.putFloat(fVefL[s][p][k]); w.putFloat(fVefR[s][p][k]);
                    w.putFloat(fTlr[s][p][k]); w.putFloat(fTrf[s][p][k]); w.putFloat(fTp2p[s][p][k]);
                    w.putFloat(fTwAL[s][p][k]); w.putFloat(fTwBL[s][p][k]); w.putFloat(fTwAR[s][p][k]); w.putFloat(fTwBR[s][p][k]);
                    w.putFloat(fTdcL[s][p][k]); w.putFloat(fTdcR[s][p][k]);
                    w.putFloat(fFadcL[s][p][k]); w.putFloat(fFadcR[s][p][k]);
                    w.putFloat(fMipL[s][p][k]); w.putFloat(fMipR[s][p][k]);
                    w.putFloat(fTres[s][p][k]);
                    w.putInt(fStatL[s][p][k]); w.putInt(fStatR[s][p][k]);
                }
            }
        }
        System.out.printf("FTOF S1 1B P30: attL=%.1f veffL=%.2f tdcconv=%.5f mipa=%.1f tres=%.3f%n",
            fAttL[0][1][29], fVefL[0][1][29], fTdcL[0][1][29], fMipL[0][1][29], fTres[0][1][29]);

        // ===================== 3. PCAL / ECin / ECout GEOMETRY & CALIBRATION =====================
        ConstantProvider ecCp = GeometryFactory.getConstants(DetectorType.ECAL, run, var);
        PCALGeant4Factory pcal = new PCALGeant4Factory(ecCp);
        ECGeant4Factory ec = new ECGeant4Factory(ecCp);

        // Preload EC CCDB (sector 1..6, layer 1..9, strip 1..68)
        double[][][] eGain=new double[6][9][68], eAttA=new double[6][9][68], eAttB=new double[6][9][68], eAttC=new double[6][9][68];
        double[][][] eVeff=new double[6][9][68], eA0=new double[6][9][68], eA1=new double[6][9][68], eA2=new double[6][9][68];
        int[][][] eStat=new int[6][9][68];
        for (int s=0;s<6;s++) for (int l=0;l<9;l++) for (int k=0;k<68;k++) {
            eGain[s][l][k]=1.0; eAttA[s][l][k]=1.0; eAttB[s][l][k]=376.0; eAttC[s][l][k]=0.0;
            eVeff[s][l][k]=18.1; eA1[s][l][k]=0.02345;
        }
        {
            String t="/calibration/ec/gain";
            for (int r=0; r<cp.length(t+"/sector"); r++) {
                int s=cp.getInteger(t+"/sector",r)-1, l=cp.getInteger(t+"/layer",r)-1, c=cp.getInteger(t+"/component",r)-1;
                if (s>=0&&s<6&&l>=0&&l<9&&c>=0&&c<68) eGain[s][l][c]=cp.getDouble(t+"/gain",r);
            }
            t="/calibration/ec/attenuation";
            for (int r=0; r<cp.length(t+"/sector"); r++) {
                int s=cp.getInteger(t+"/sector",r)-1, l=cp.getInteger(t+"/layer",r)-1, c=cp.getInteger(t+"/component",r)-1;
                if (s>=0&&s<6&&l>=0&&l<9&&c>=0&&c<68) {
                    eAttA[s][l][c]=cp.getDouble(t+"/A",r); eAttB[s][l][c]=cp.getDouble(t+"/B",r); eAttC[s][l][c]=cp.getDouble(t+"/C",r);
                }
            }
            t="/calibration/ec/effective_velocity";
            for (int r=0; r<cp.length(t+"/sector"); r++) {
                int s=cp.getInteger(t+"/sector",r)-1, l=cp.getInteger(t+"/layer",r)-1, c=cp.getInteger(t+"/component",r)-1;
                if (s>=0&&s<6&&l>=0&&l<9&&c>=0&&c<68) eVeff[s][l][c]=cp.getDouble(t+"/veff",r);
            }
            t="/calibration/ec/timing";
            for (int r=0; r<cp.length(t+"/sector"); r++) {
                int s=cp.getInteger(t+"/sector",r)-1, l=cp.getInteger(t+"/layer",r)-1, c=cp.getInteger(t+"/component",r)-1;
                if (s>=0&&s<6&&l>=0&&l<9&&c>=0&&c<68) {
                    eA0[s][l][c]=cp.getDouble(t+"/a0",r); eA1[s][l][c]=cp.getDouble(t+"/a1",r); eA2[s][l][c]=cp.getDouble(t+"/a2",r);
                }
            }
            t="/calibration/ec/status";
            for (int r=0; r<cp.length(t+"/sector"); r++) {
                int s=cp.getInteger(t+"/sector",r)-1, l=cp.getInteger(t+"/layer",r)-1, c=cp.getInteger(t+"/component",r)-1;
                if (s>=0&&s<6&&l>=0&&l<9&&c>=0&&c<68) eStat[s][l][c]=cp.getInteger(t+"/status",r);
            }
        }

        // Write ECStackGeom[6][3]
        // Store per-sector/stack frontal plane + local basis + exact strip centers
        double[][][] stackOrig = new double[6][3][3];
        double[][][] stackNorm = new double[6][3][3];
        double[][][] stackU    = new double[6][3][3];
        double[][][] stackV    = new double[6][3][3];
        for (int s=0; s<6; s++) {
            double phi_sec = Math.toRadians(60.0 * s);
            double[] sec_y = {-Math.sin(phi_sec), Math.cos(phi_sec), 0.0};
            for (int st=0; st<3; st++) {
                Plane3D fp;
                int nlay;
                double zStart, dzLay, leadT;
                if (st == 0) {
                    fp = pcal.getFrontalFace(s+1);
                    nlay = 15; zStart = 0.6; dzLay = 1.24; leadT = 0.22;
                } else if (st == 1) {
                    fp = ec.getFrontalFace(s+1);
                    nlay = 15; zStart = 0.6; dzLay = 1.238; leadT = 0.20;
                } else {
                    // ECout starts right after 15 layers of ECin
                    fp = ec.getFrontalFace(s+1);
                    nlay = 24; zStart = 0.6 + 15 * 1.238; dzLay = 1.238; leadT = 0.20;
                }
                Point3D fo = fp.point();
                Vector3D fn = fp.normal();
                double[] nv = norm(fn.x(), fn.y(), fn.z());
                if (nv[2] < 0) { nv[0]=-nv[0]; nv[1]=-nv[1]; nv[2]=-nv[2]; }
                // Shift ECout origin along normal to its actual front face (layer 16 of EC)
                double[] orig = {fo.x(), fo.y(), fo.z()};
                if (st == 2) {
                    G4Trap p16 = ec.getPaddle(s+1, 16, 18);
                    Vector3d c16 = p16.getGlobalPosition();
                    double dz = (c16.x-orig[0])*nv[0] + (c16.y-orig[1])*nv[1] + (c16.z-orig[2])*nv[2];
                    orig[0] += dz*nv[0]; orig[1] += dz*nv[1]; orig[2] += dz*nv[2];
                    zStart = 0.0;
                }
                // Local u_axis (radial-up in sector plane), v_axis (horizontal sector y)
                double[] v_ax = norm(sec_y[0] - dot(sec_y, nv)*nv[0],
                                     sec_y[1] - dot(sec_y, nv)*nv[1],
                                     sec_y[2] - dot(sec_y, nv)*nv[2]);
                double[] u_ax = norm(cross(v_ax, nv)[0], cross(v_ax, nv)[1], cross(v_ax, nv)[2]);
                // Orient u_ax outward (dot with sector radial > 0)
                double[] sec_r = {Math.cos(phi_sec), Math.sin(phi_sec), 0.0};
                if (dot(u_ax, sec_r) < 0) { u_ax[0]=-u_ax[0]; u_ax[1]=-u_ax[1]; u_ax[2]=-u_ax[2]; }
                stackOrig[s][st] = orig; stackNorm[s][st] = nv; stackU[s][st] = u_ax; stackV[s][st] = v_ax;

                // Estimate triangle bounding vertices from U-strip 1 and last U-strip
                int nU = (st==0) ? pcal.getNumberOfPaddles(1) : ec.getNumberOfPaddles();
                int refLay = (st==0) ? 1 : (st==1 ? 1 : 16);
                G4Trap tFirst = (st==0) ? pcal.getPaddle(s+1, 1, 1) : ec.getPaddle(s+1, refLay, 1);
                G4Trap tLast  = (st==0) ? pcal.getPaddle(s+1, 1, nU) : ec.getPaddle(s+1, refLay, nU);
                Line3d lF = tFirst.getLineX(), lL = tLast.getLineX();
                // 3 corners: bottom apex (~mid of strip 1), top-left & top-right (ends of last U strip)
                double[] pApex = {0.5*(lF.origin().x+lF.end().x)-orig[0], 0.5*(lF.origin().y+lF.end().y)-orig[1], 0.5*(lF.origin().z+lF.end().z)-orig[2]};
                double[] pTL   = {lL.origin().x-orig[0], lL.origin().y-orig[1], lL.origin().z-orig[2]};
                double[] pTR   = {lL.end().x-orig[0], lL.end().y-orig[1], lL.end().z-orig[2]};

                w.putFloat3(orig[0], orig[1], orig[2]);
                w.putFloat3(nv[0], nv[1], nv[2]);
                w.putFloat3(u_ax[0], u_ax[1], u_ax[2]);
                w.putFloat3(v_ax[0], v_ax[1], v_ax[2]);
                w.putFloat(dot(pApex, u_ax)); w.putFloat(dot(pApex, v_ax));
                w.putFloat(dot(pTL, u_ax));   w.putFloat(dot(pTL, v_ax));
                w.putFloat(dot(pTR, u_ax));   w.putFloat(dot(pTR, v_ax));
                w.putInt(nlay);
                w.putFloat(zStart); w.putFloat(dzLay); w.putFloat(1.0); w.putFloat(leadT);
                for (int il=0; il<39; il++) w.putInt(il % 3); // U=0, V=1, W=2 repeating
            }
        }
        // Precompute strip geometry for ECViewGeom[6][9] and ECStrip[6][9][68]
        int[] viewNStrips = {68, 62, 62, 36, 36, 36, 36, 36, 36};
        // Representative physical layer for each view (1-based):
        // PCAL: U=1, V=2, W=3; ECin: U=1, V=2, W=3; ECout: U=16, V=17, W=18
        int[] viewPhysLay = {1, 2, 3, 1, 2, 3, 16, 17, 18};
        double[][][] vPerp = new double[6][9][3];
        double[][][] vAxis = new double[6][9][3];
        double[][] vSign = new double[6][9];
        double[][][] stripCen = new double[6][9][68*3];
        double[][][] stripP   = new double[6][9][68];
        double[][][] stripS   = new double[6][9][68];
        double[][][] stripHL  = new double[6][9][68];

        for (int s=0; s<6; s++) {
            for (int vw=0; vw<9; vw++) {
                int st = vw / 3;
                int vIdx = vw % 3; // 0=U, 1=V, 2=W
                int ns = viewNStrips[vw];
                int play = viewPhysLay[vw];
                double[] orig = stackOrig[s][st];
                double[] nv = stackNorm[s][st];

                G4Trap t0 = (st==0) ? pcal.getPaddle(s+1, play, 1)  : ec.getPaddle(s+1, play, 1);
                G4Trap tM = (st==0) ? pcal.getPaddle(s+1, play, ns/2) : ec.getPaddle(s+1, play, ns/2);
                G4Trap tN = (st==0) ? pcal.getPaddle(s+1, play, ns) : ec.getPaddle(s+1, play, ns);
                Line3d lM = tM.getLineX();
                double[] s_ax = norm(lM.end().x-lM.origin().x, lM.end().y-lM.origin().y, lM.end().z-lM.origin().z);
                // Project s_ax into stack frontal plane
                s_ax = norm(s_ax[0]-dot(s_ax,nv)*nv[0], s_ax[1]-dot(s_ax,nv)*nv[1], s_ax[2]-dot(s_ax,nv)*nv[2]);
                Vector3d c0 = t0.getGlobalPosition(), cN = tN.getGlobalPosition();
                double[] dCN = {cN.x-c0.x, cN.y-c0.y, cN.z-c0.z};
                double[] p_ax = norm(dCN[0]-dot(dCN,s_ax)*s_ax[0]-dot(dCN,nv)*nv[0],
                                     dCN[1]-dot(dCN,s_ax)*s_ax[1]-dot(dCN,nv)*nv[1],
                                     dCN[2]-dot(dCN,s_ax)*s_ax[2]-dot(dCN,nv)*nv[2]);
                vAxis[s][vw] = s_ax;
                vPerp[s][vw] = p_ax;
                // From ecal_hitprocess.cc: U(v=0): +xlocal, V(v=1): +xlocal, W(v=2): EC(-xlocal), PCAL(+xlocal)
                // Empirically verified vs GEMC 5.14 BASE: PCAL U/V/W=-1,-1,-1; ECin U/V/W=-1,-1,+1; ECout U/V/W=-1,-1,+1
                vSign[s][vw] = (vIdx == 2 && st > 0) ? 1.0 : -1.0;

                for (int k=0; k<ns; k++) {
                    G4Trap tk = (st==0) ? pcal.getPaddle(s+1, play, k+1) : ec.getPaddle(s+1, play, k+1);
                    Line3d lk = tk.getLineX();
                    double mx = 0.5*(lk.origin().x+lk.end().x), my = 0.5*(lk.origin().y+lk.end().y), mz = 0.5*(lk.origin().z+lk.end().z);
                    double len = Math.sqrt(Math.pow(lk.end().x-lk.origin().x,2)+Math.pow(lk.end().y-lk.origin().y,2)+Math.pow(lk.end().z-lk.origin().z,2));
                    stripCen[s][vw][3*k+0] = mx; stripCen[s][vw][3*k+1] = my; stripCen[s][vw][3*k+2] = mz;
                    double[] rel = {mx-orig[0], my-orig[1], mz-orig[2]};
                    stripP[s][vw][k] = dot(rel, p_ax);
                    stripS[s][vw][k] = dot(rel, s_ax);
                    stripHL[s][vw][k] = 0.5 * len;
                }
                w.putInt(ns);
                w.putFloat3(p_ax[0], p_ax[1], p_ax[2]);
                w.putFloat3(s_ax[0], s_ax[1], s_ax[2]);
                w.putFloat(vSign[s][vw]);
                w.putFloat(stripP[s][vw][0]);
                w.putFloat((stripP[s][vw][ns-1] - stripP[s][vw][0]) / (ns - 1));
            }
        }
        // Write ECStrip[6][9][68]
        for (int s=0; s<6; s++) {
            for (int vw=0; vw<9; vw++) {
                int ns = viewNStrips[vw];
                for (int k=0; k<68; k++) {
                    if (k < ns) {
                        double pcur = stripP[s][vw][k];
                        double pmin = (k==0) ? (pcur - 0.5*(stripP[s][vw][1]-pcur)) : 0.5*(stripP[s][vw][k-1]+pcur);
                        double pmax = (k==ns-1) ? (pcur + 0.5*(pcur-stripP[s][vw][k-1])) : 0.5*(pcur+stripP[s][vw][k+1]);
                        w.putFloat3(stripCen[s][vw][3*k], stripCen[s][vw][3*k+1], stripCen[s][vw][3*k+2]);
                        w.putFloat(pmin); w.putFloat(pmax);
                        w.putFloat(stripS[s][vw][k]); w.putFloat(stripHL[s][vw][k]);
                    } else {
                        for (int q=0; q<7; q++) w.putFloat(0.0);
                    }
                    w.putFloat(eAttA[s][vw][k]); w.putFloat(eAttB[s][vw][k]); w.putFloat(eAttC[s][vw][k]);
                    w.putFloat(eVeff[s][vw][k]); w.putFloat(eGain[s][vw][k]);
                    w.putFloat(eA0[s][vw][k]); w.putFloat(eA1[s][vw][k]); w.putFloat(eA2[s][vw][k]);
                    w.putInt(eStat[s][vw][k]);
                }
            }
        }
        System.out.printf("PCAL S1 U1..68: p=[%.1f..%.1f] cm, hl1=%.1f hl68=%.1f attB=%.1f gain=%.4f a1=%.5f%n",
            stripP[0][0][0], stripP[0][0][67], stripHL[0][0][0], stripHL[0][0][67], eAttB[0][0][30], eGain[0][0][30], eA1[0][0][30]);

        // ===================== 4. HTCC CALIBRATION =====================
        double[][][] hGain=new double[6][2][4], hMcG=new double[6][2][4], hMcS=new double[6][2][4], hTsh=new double[6][2][4];
        int[][][] hStat=new int[6][2][4];
        for (int s=0;s<6;s++) for (int h=0;h<2;h++) for (int rg=0;rg<4;rg++) { hGain[s][h][rg]=100.0; hMcG[s][h][rg]=1.0; hMcS[s][h][rg]=0.3; }
        {
            String t="/calibration/htcc/gain";
            for (int r=0; r<cp.length(t+"/sector"); r++) {
                int s=cp.getInteger(t+"/sector",r)-1, h=cp.getInteger(t+"/layer",r)-1, c=cp.getInteger(t+"/component",r)-1;
                if (s>=0&&s<6&&h>=0&&h<2&&c>=0&&c<4) hGain[s][h][c]=cp.getDouble(t+"/gain",r);
            }
            t="/calibration/htcc/mc_gain";
            if (cp.hasConstant(t+"/sector")) for (int r=0; r<cp.length(t+"/sector"); r++) {
                int s=cp.getInteger(t+"/sector",r)-1, h=cp.getInteger(t+"/layer",r)-1, c=cp.getInteger(t+"/component",r)-1;
                if (s>=0&&s<6&&h>=0&&h<2&&c>=0&&c<4) hMcG[s][h][c]=cp.getDouble(t+"/correction",r);
            }
            t="/calibration/htcc/mc_smear";
            if (cp.hasConstant(t+"/sector")) for (int r=0; r<cp.length(t+"/sector"); r++) {
                int s=cp.getInteger(t+"/sector",r)-1, h=cp.getInteger(t+"/layer",r)-1, c=cp.getInteger(t+"/component",r)-1;
                if (s>=0&&s<6&&h>=0&&h<2&&c>=0&&c<4) hMcS[s][h][c]=cp.getDouble(t+"/correction",r);
            }
            t="/calibration/htcc/time";
            for (int r=0; r<cp.length(t+"/sector"); r++) {
                int s=cp.getInteger(t+"/sector",r)-1, h=cp.getInteger(t+"/layer",r)-1, c=cp.getInteger(t+"/component",r)-1;
                if (s>=0&&s<6&&h>=0&&h<2&&c>=0&&c<4) hTsh[s][h][c]=cp.getDouble(t+"/shift",r);
            }
            t="/calibration/htcc/status";
            for (int r=0; r<cp.length(t+"/sector"); r++) {
                int s=cp.getInteger(t+"/sector",r)-1, h=cp.getInteger(t+"/layer",r)-1, c=cp.getInteger(t+"/component",r)-1;
                if (s>=0&&s<6&&h>=0&&h<2&&c>=0&&c<4) hStat[s][h][c]=cp.getInteger(t+"/status",r);
            }
        }
        for (int s=0;s<6;s++) for (int h=0;h<2;h++) for (int rg=0;rg<4;rg++) {
            w.putFloat(hGain[s][h][rg]); w.putFloat(hMcG[s][h][rg]); w.putFloat(hMcS[s][h][rg]); w.putFloat(hTsh[s][h][rg]);
            w.putInt(hStat[s][h][rg]);
        }

        // ===================== 5. BST (SVT) GEOMETRY (shifted -3.0 cm in z!) =====================
        // Parse exact sector & module hierarchy from clas12Tags/experiments/clas12/bst/bst__geometry_default.txt
        double[][][] bstC = new double[6][18][3];
        double[][][] bstUx = new double[6][18][3], bstUy = new double[6][18][3], bstUz = new double[6][18][3];
        int[][] bstValid = new int[6][18];
        {
            // Standard CLAS12 SVT geometry (identical to bst__geometry_default.txt, shifted -3.0 cm in z):
            // Regions 1,2,3 have Nsec = 10, 14, 18; Radii = 6.53, 9.31, 12.05 cm (layers 1..6 = inner/outer of R1,R2,R3)
            // Let's parse exact positions & rotations from bst__geometry_default.txt!
            Map<String, double[]> posMap = new HashMap<>();
            Map<String, double[]> rotMap = new HashMap<>();
            Map<String, String> mothMap = new HashMap<>();
            List<String> lines = Files.readAllLines(Paths.get(expDir + "/bst/bst__geometry_default.txt"));
            for (String ln : lines) {
                String[] parts = ln.split("\\|");
                if (parts.length < 8) continue;
                String nm = parts[0].trim(), mo = parts[1].trim();
                String[] ps = parts[3].trim().split("\\s+");
                String[] rs = parts[4].trim().split("\\s+");
                double[] pv = new double[3], rv = new double[3];
                for (int i=0;i<3 && i<ps.length;i++) {
                    String tok = ps[i];
                    if (tok.endsWith("*cm")) pv[i] = Double.parseDouble(tok.replace("*cm",""));
                    else if (tok.endsWith("*mm")) pv[i] = 0.1*Double.parseDouble(tok.replace("*mm",""));
                    else pv[i] = Double.parseDouble(tok);
                }
                int roff = (rs.length >= 4 && rs[0].contains("ordered")) ? 2 : 0;
                for (int i=0;i<3 && i+roff<rs.length;i++) {
                    String tok = rs[i+roff];
                    if (tok.endsWith("*deg")) rv[i] = Math.toRadians(Double.parseDouble(tok.replace("*deg","")));
                    else if (tok.endsWith("*rad")) rv[i] = Double.parseDouble(tok.replace("*rad",""));
                    else rv[i] = Double.parseDouble(tok);
                }
                posMap.put(nm, pv); rotMap.put(nm, rv); mothMap.put(nm, mo);
            }
            int[] nsecR = {10, 14, 18};
            for (int reg=1; reg<=3; reg++) {
                for (int mod=1; mod<=2; mod++) {
                    int lay = 2*(reg-1) + (mod-1); // 0..5
                    for (int sec=1; sec<=nsecR[reg-1]; sec++) {
                        String mname = "module_m" + mod + "_s" + sec + "_r" + reg;
                        String sname = "sector" + sec + "_r" + reg;
                        String rname = "region" + reg;
                        if (!posMap.containsKey(mname) || !posMap.containsKey(sname)) continue;
                        double[] rp = posMap.containsKey(rname) ? posMap.get(rname) : new double[]{0,0,0};
                        double[] mp = posMap.get(mname);
                        double[] sp = posMap.get(sname);
                        double[] sr = rotMap.get(sname); // ordered: zyx -> sr[0] is rotZ!
                        double ang = -sr[0];
                        double ca = Math.cos(ang), sa = Math.sin(ang);
                        double gx = rp[0] + sp[0] + ca*mp[0] - sa*mp[1];
                        double gy = rp[1] + sp[1] + sa*mp[0] + ca*mp[1];
                        double gz = rp[2] + sp[2] + mp[2] - 3.0; // region z (-7.926/-3.982/-0.064) + module z + (-3.0 cm rgm shift)!
                        bstC[lay][sec-1] = new double[]{gx, gy, gz};
                        bstUx[lay][sec-1] = new double[]{ca, sa, 0};
                        bstUy[lay][sec-1] = new double[]{-sa, ca, 0};
                        bstUz[lay][sec-1] = new double[]{0, 0, 1};
                        bstValid[lay][sec-1] = 1;
                    }
                }
            }
        }
        for (int lay=0; lay<6; lay++) {
            for (int sec=0; sec<18; sec++) {
                w.putFloat3(bstC[lay][sec][0], bstC[lay][sec][1], bstC[lay][sec][2]);
                w.putFloat3(bstUx[lay][sec][0], bstUx[lay][sec][1], bstUx[lay][sec][2]);
                w.putFloat3(bstUy[lay][sec][0], bstUy[lay][sec][1], bstUy[lay][sec][2]);
                w.putFloat3(bstUz[lay][sec][0], bstUz[lay][sec][1], bstUz[lay][sec][2]);
                w.putFloat(-11.1737); w.putFloat(0.0); w.putFloat(11.1737); // sensor_z cm
                w.putFloat(2.1); w.putFloat(0.016); w.putFloat(5.58125);    // hx, hy, hz_sensor cm
                w.putInt(bstValid[lay][sec]);
            }
        }
        System.out.printf("BST L1 S1: c=(%.3f, %.3f, %.3f) cm, valid=%d%n",
            bstC[0][0][0], bstC[0][0][1], bstC[0][0][2], bstValid[0][0]);

        // ===================== 6. BMT (MICROMEGAS) GEOMETRY (shifted -3.0 cm in z!) =====================
        {
            String t = "/geometry/cvt/mvt/bmt_layer_noshim";
            int n = cp.length(t + "/Layer");
            int[] bAxis = new int[6], bNstr = new int[6];
            double[] bRad = new double[6], bZmin = new double[6], bZmax = new double[6], bDrift = new double[6];
            double[][] bPmin = new double[6][3], bPmax = new double[6][3];
            for (int r=0; r<n; r++) {
                int l = cp.getInteger(t+"/Layer", r) - 1;
                if (l < 0 || l >= 6) continue;
                int s = cp.getInteger(t+"/Nsector", r) - 1;
                bAxis[l] = cp.getInteger(t+"/Axis", r);
                bRad[l]  = cp.getDouble(t+"/Radius", r) * 0.1; // mm -> cm
                bZmin[l] = cp.getDouble(t+"/Zmin", r) * 0.1 - 3.0; // -3.0 cm rgm shift!
                bZmax[l] = cp.getDouble(t+"/Zmax", r) * 0.1 - 3.0;
                bNstr[l] = cp.getInteger(t+"/Nstrip", r);
                bDrift[l] = cp.getDouble(t+"/Drift", r) * 0.1;
                if (s >= 0 && s < 3) {
                    bPmin[l][s] = Math.toRadians(cp.getDouble(t+"/Phi_min", r));
                    bPmax[l][s] = Math.toRadians(cp.getDouble(t+"/Phi_max", r));
                }
            }
            for (int l=0; l<6; l++) {
                String stbl = "/geometry/cvt/mvt/bmt_strip_L" + (l + 1);
                int ng = Math.min(16, cp.length(stbl + "/Group_size"));
                int[] gSize = new int[16];
                double[] gPitch = new double[16];
                for (int g = 0; g < ng; g++) {
                    gSize[g] = cp.getInteger(stbl + "/Group_size", g);
                    double p_mm = cp.getDouble(stbl + "/Pitch", g);
                    // C-tile (axis==0): cm; Z-tile (axis==1): angular pitch rad = p_mm / R_mm
                    gPitch[g] = (bAxis[l] == 0) ? (p_mm * 0.1) : (p_mm / (bRad[l] * 10.0));
                }
                double ph0 = Math.toRadians(cp.getDouble(t+"/Phi_min", l));
                double ph1 = Math.toRadians(cp.getDouble(t+"/Phi_max", l));
                // Exact BMT_hitprocess.cc lines 78-84: Z-tiles redefine EDGE1/EDGE2 from Nstrips*angular_pitch!
                if (bAxis[l] == 1 && ng > 0) {
                    double mid = 0.5 * (ph0 + ph1);
                    double halfSpan = 0.5 * gSize[0] * gPitch[0];
                    ph0 = mid - halfSpan;
                    ph1 = mid + halfSpan;
                }
                double[] secShift = {Math.toRadians(120.0), 0.0, Math.toRadians(240.0)};
                for (int s=0; s<3; s++) {
                    bPmin[l][s] = ph0 + secShift[s];
                    bPmax[l][s] = ph1 + secShift[s];
                }
                double pitch = (bAxis[l] == 0) ? ((bZmax[l] - bZmin[l]) / Math.max(1, bNstr[l]))
                                               : (ng > 0 ? gPitch[0] : (bPmax[l][0] - bPmin[l][0]) / Math.max(1, bNstr[l]));
                // Exact /calibration/mvt/lorentz at 50 kG: Z (E=6000 V/cm)->29.35 deg, C (E=5000 V/cm)->36.33 deg
                double lorDeg = (bAxis[l] == 1) ? 29.3529 : 36.3308;
                w.putInt(bAxis[l]);
                w.putFloat(bRad[l]); w.putFloat(bZmin[l]); w.putFloat(bZmax[l]);
                for (int s=0; s<3; s++) w.putFloat(bPmin[l][s]);
                for (int s=0; s<3; s++) w.putFloat(bPmax[l][s]);
                w.putInt(bNstr[l]);
                w.putFloat(bDrift[l]); w.putFloat(pitch); w.putFloat(Math.toRadians(lorDeg));
                w.putInt(ng);
                for (int g = 0; g < 16; g++) w.putInt(gSize[g]);
                for (int g = 0; g < 16; g++) w.putFloat(gPitch[g]);
            }
            System.out.printf("BMT L1..6 radii(cm): %.2f %.2f %.2f %.2f %.2f %.2f%n",
                bRad[0], bRad[1], bRad[2], bRad[3], bRad[4], bRad[5]);
        }

        // ===================== 7. CTOF GEOMETRY & CALIBRATION =====================
        ConstantProvider ctofCp = GeometryFactory.getConstants(DetectorType.CTOF, run, var);
        CTOFGeant4Factory ctof = new CTOFGeant4Factory(ctofCp);
        double[] cAttU=new double[48], cAttD=new double[48], cVefU=new double[48], cVefD=new double[48];
        double[] cTud=new double[48], cTrf=new double[48], cTp2p=new double[48];
        double[] cTdcU=new double[48], cTdcD=new double[48], cFadcU=new double[48], cFadcD=new double[48];
        double[] cMipU=new double[48], cMipD=new double[48], cTres=new double[48];
        int[] cStatU=new int[48], cStatD=new int[48];
        Arrays.fill(cAttU, 140); Arrays.fill(cAttD, 140); Arrays.fill(cVefU, 16); Arrays.fill(cVefD, 16);
        Arrays.fill(cTdcU, 0.02345); Arrays.fill(cTdcD, 0.02345); Arrays.fill(cMipU, 800); Arrays.fill(cMipD, 800); Arrays.fill(cTres, 0.065);
        {
            String t="/calibration/ctof/attenuation";
            for (int r=0; r<cp.length(t+"/component"); r++) { int c=cp.getInteger(t+"/component",r)-1; if(c>=0&&c<48){cAttU[c]=cp.getDouble(t+"/attlen_upstream",r); cAttD[c]=cp.getDouble(t+"/attlen_downstream",r);} }
            t="/calibration/ctof/effective_velocity";
            for (int r=0; r<cp.length(t+"/component"); r++) { int c=cp.getInteger(t+"/component",r)-1; if(c>=0&&c<48){cVefU[c]=cp.getDouble(t+"/veff_upstream",r); cVefD[c]=cp.getDouble(t+"/veff_downstream",r);} }
            t="/calibration/ctof/time_offsets";
            for (int r=0; r<cp.length(t+"/component"); r++) { int c=cp.getInteger(t+"/component",r)-1; if(c>=0&&c<48){cTud[c]=cp.getDouble(t+"/upstream_downstream",r); cTrf[c]=cp.getDouble(t+"/rfpad",r); cTp2p[c]=cp.getDouble(t+"/paddle2paddle",r);} }
            t="/calibration/ctof/tdc_conv";
            for (int r=0; r<cp.length(t+"/component"); r++) { int c=cp.getInteger(t+"/component",r)-1; if(c>=0&&c<48){cTdcU[c]=cp.getDouble(t+"/upstream",r); cTdcD[c]=cp.getDouble(t+"/downstream",r);} }
            t="/calibration/ctof/fadc_offset";
            for (int r=0; r<cp.length(t+"/component"); r++) { int c=cp.getInteger(t+"/component",r)-1; if(c>=0&&c<48){cFadcU[c]=cp.getDouble(t+"/upstream",r); cFadcD[c]=cp.getDouble(t+"/downstream",r);} }
            t="/calibration/ctof/gain_balance";
            for (int r=0; r<cp.length(t+"/component"); r++) { int c=cp.getInteger(t+"/component",r)-1; if(c>=0&&c<48){cMipU[c]=cp.getDouble(t+"/mipa_upstream",r); cMipD[c]=cp.getDouble(t+"/mipa_downstream",r);} }
            t="/calibration/ctof/tres";
            for (int r=0; r<cp.length(t+"/component"); r++) { int c=cp.getInteger(t+"/component",r)-1; if(c>=0&&c<48){cTres[c]=cp.getDouble(t+"/tres",r);} }
            t="/calibration/ctof/status";
            for (int r=0; r<cp.length(t+"/component"); r++) { int c=cp.getInteger(t+"/component",r)-1; if(c>=0&&c<48){cStatU[c]=cp.getInteger(t+"/stat_upstream",r); cStatD[c]=cp.getInteger(t+"/stat_downstream",r);} }
        }
        double[] cgR=new double[48], cgThk=new double[48], cgLen=new double[48], cgOff=new double[48], cgAng=new double[48];
        for (int k=0; k<48; k++) { cgR[k]=25.11; cgThk[k]=3.0226; cgLen[k]=88.9; cgOff[k]=-8.987; cgAng[k]=(k+0.5)*7.5; }
        {
            String t = "/geometry/ctof/ctof";
            for (int r=0; r<cp.length(t+"/component"); r++) {
                int c = cp.getInteger(t+"/component", r) - 1;
                if (c >= 0 && c < 48) {
                    cgR[c] = cp.getDouble(t+"/radius", r);
                    cgThk[c] = cp.getDouble(t+"/thickness", r);
                    cgLen[c] = cp.getDouble(t+"/length", r);
                    cgOff[c] = cp.getDouble(t+"/offset", r);
                    cgAng[c] = cp.getDouble(t+"/angle", r);
                }
            }
        }
        for (int k=0; k<48; k++) {
            double R = cgR[k] + 0.5 * cgThk[k]; // exact mid-radius 26.6213 cm
            double phi = Math.toRadians(cgAng[k]); // exact 3.75, 11.25, ... deg!
            double zc = cgOff[k];
            double px = R * Math.cos(phi), py = R * Math.sin(phi);
            double zmin = zc - 0.5 * cgLen[k], zmax = zc + 0.5 * cgLen[k];
            w.putFloat3(px, py, zc);
            w.putFloat(R); w.putFloat(phi);
            w.putFloat(zmin); w.putFloat(zmax);
            w.putFloat(Math.PI / 48.0);
            w.putFloat(cgThk[k]);
            w.putFloat(cAttU[k]); w.putFloat(cAttD[k]);
            w.putFloat(cVefU[k]); w.putFloat(cVefD[k]);
            w.putFloat(cTud[k]); w.putFloat(cTrf[k]); w.putFloat(cTp2p[k]);
            w.putFloat(cTdcU[k]); w.putFloat(cTdcD[k]);
            w.putFloat(cFadcU[k]); w.putFloat(cFadcD[k]);
            w.putFloat(cMipU[k]); w.putFloat(cMipD[k]);
            w.putFloat(cTres[k]);
            w.putInt(cStatU[k]); w.putInt(cStatD[k]);
        }

        // ===================== 8. CND GEOMETRY & CALIBRATION =====================
        double[] cndRin = {29.0, 32.1, 35.2}, cndRout = {32.0, 35.1, 38.2};
        double[] cndZc  = {-6.242, -3.728, -2.014}, cndHL = {33.286, 35.0, 36.714};
        double[][][] nAtt=new double[24][3][2], nVef=new double[24][3][2], nUel=new double[24][3][2], nUtl=new double[24][3][2];
        double[][][] nTlr=new double[24][3][2], nTly=new double[24][3][2], nTdc=new double[24][3][2];
        double[][][] nMipD=new double[24][3][2], nMipI=new double[24][3][2];
        int[][][] nStat=new int[24][3][2];
        for (int s=0;s<24;s++) for (int l=0;l<3;l++) for (int c=0;c<2;c++) {
            nAtt[s][l][c]=150; nVef[s][l][c]=16; nUel[s][l][c]=0.6; nUtl[s][l][c]=0.5;
            nTdc[s][l][c]=0.02345; nMipD[s][l][c]=500; nMipI[s][l][c]=300;
        }
        {
            String t="/calibration/cnd/Attenuation";
            for (int r=0; r<cp.length(t+"/sector"); r++) { int s=cp.getInteger(t+"/sector",r)-1, l=cp.getInteger(t+"/layer",r)-1; if(s>=0&&s<24&&l>=0&&l<3){nAtt[s][l][0]=cp.getDouble(t+"/attlen_L",r); nAtt[s][l][1]=cp.getDouble(t+"/attlen_R",r);} }
            t="/calibration/cnd/EffV";
            for (int r=0; r<cp.length(t+"/sector"); r++) { int s=cp.getInteger(t+"/sector",r)-1, l=cp.getInteger(t+"/layer",r)-1; if(s>=0&&s<24&&l>=0&&l<3){nVef[s][l][0]=cp.getDouble(t+"/veff_L",r); nVef[s][l][1]=cp.getDouble(t+"/veff_R",r);} }
            t="/calibration/cnd/Energy";
            for (int r=0; r<cp.length(t+"/sector"); r++) { int s=cp.getInteger(t+"/sector",r)-1, l=cp.getInteger(t+"/layer",r)-1; if(s>=0&&s<24&&l>=0&&l<3){nMipD[s][l][0]=cp.getDouble(t+"/mip_dir_L",r); nMipI[s][l][0]=cp.getDouble(t+"/mip_indir_L",r); nMipD[s][l][1]=cp.getDouble(t+"/mip_dir_R",r); nMipI[s][l][1]=cp.getDouble(t+"/mip_indir_R",r);} }
            t="/calibration/cnd/UturnEloss";
            for (int r=0; r<cp.length(t+"/sector"); r++) { int s=cp.getInteger(t+"/sector",r)-1, l=cp.getInteger(t+"/layer",r)-1; if(s>=0&&s<24&&l>=0&&l<3){double v=cp.getDouble(t+"/uturn_eloss",r); nUel[s][l][0]=nUel[s][l][1]=v;} }
            t="/calibration/cnd/UturnTloss";
            for (int r=0; r<cp.length(t+"/sector"); r++) { int s=cp.getInteger(t+"/sector",r)-1, l=cp.getInteger(t+"/layer",r)-1; if(s>=0&&s<24&&l>=0&&l<3){double v=cp.getDouble(t+"/uturn_tloss",r); nUtl[s][l][0]=nUtl[s][l][1]=v;} }
            t="/calibration/cnd/TimeOffsets_LR";
            for (int r=0; r<cp.length(t+"/sector"); r++) { int s=cp.getInteger(t+"/sector",r)-1, l=cp.getInteger(t+"/layer",r)-1; if(s>=0&&s<24&&l>=0&&l<3){double v=cp.getDouble(t+"/time_offset_LR",r); nTlr[s][l][0]=nTlr[s][l][1]=v;} }
            t="/calibration/cnd/TimeOffsets_layer";
            for (int r=0; r<cp.length(t+"/sector"); r++) { int s=cp.getInteger(t+"/sector",r)-1, l=cp.getInteger(t+"/layer",r)-1; if(s>=0&&s<24&&l>=0&&l<3){double v=cp.getDouble(t+"/time_offset_layer",r); nTly[s][l][0]=nTly[s][l][1]=v;} }
            t="/calibration/cnd/TDC_conv";
            for (int r=0; r<cp.length(t+"/sector"); r++) { int s=cp.getInteger(t+"/sector",r)-1, l=cp.getInteger(t+"/layer",r)-1; if(s>=0&&s<24&&l>=0&&l<3){nTdc[s][l][0]=cp.getDouble(t+"/slope_L",r); nTdc[s][l][1]=cp.getDouble(t+"/slope_R",r);} }
            t="/calibration/cnd/Status_LR";
            for (int r=0; r<cp.length(t+"/sector"); r++) { int s=cp.getInteger(t+"/sector",r)-1, l=cp.getInteger(t+"/layer",r)-1; if(s>=0&&s<24&&l>=0&&l<3){nStat[s][l][0]=cp.getInteger(t+"/status_L",r); nStat[s][l][1]=cp.getInteger(t+"/status_R",r);} }
        }
        for (int s=0; s<24; s++) {
            double secPhi = Math.toRadians(s * 15.0);
            for (int l=0; l<3; l++) {
                for (int c=0; c<2; c++) {
                    double pPhi = secPhi + (c == 0 ? -Math.toRadians(3.75) : Math.toRadians(3.75));
                    w.putFloat(cndRin[l]); w.putFloat(cndRout[l]);
                    w.putFloat(cndZc[l]); w.putFloat(cndHL[l]);
                    w.putFloat(pPhi); w.putFloat(Math.toRadians(3.75));
                    w.putFloat(nAtt[s][l][c]); w.putFloat(nVef[s][l][c]);
                    w.putFloat(nUel[s][l][c]); w.putFloat(nUtl[s][l][c]);
                    w.putFloat(nTlr[s][l][c]); w.putFloat(nTly[s][l][c]);
                    w.putFloat(nTdc[s][l][c]);
                    w.putFloat(nMipD[s][l][c]); w.putFloat(nMipI[s][l][c]);
                    w.putInt(nStat[s][l][c]);
                }
            }
        }

        // ===================== 9. RF & EC GLOBAL =====================
        double rfClock = getD(cp, "/calibration/eb/rf/config/clock", 0, 2.004);
        double rfPrescale = getD(cp, "/calibration/eb/rf/config/cycles", 0, 40.0);
        double rfOff1 = getD(cp, "/calibration/eb/rf/offset/offset", 0, 0.0);
        double rfOff2 = getD(cp, "/calibration/eb/rf/offset/offset", 1, 0.0);
        double ecGlobOff = getD(cp, "/calibration/ec/tdc_global_offset/offset", 0, 0.0);
        w.putFloat(rfClock); w.putFloat(rfPrescale); w.putFloat(rfOff1); w.putFloat(rfOff2);
        w.putFloat(ecGlobOff); w.putFloat(1e-4); w.putFloat(1.0); w.putFloat(0.0);
        System.out.printf("RF: clock=%.4f prescale=%.1f off1=%.3f off2=%.3f ecGlobOff=%.3f%n",
            rfClock, rfPrescale, rfOff1, rfOff2, ecGlobOff);

        System.out.printf("DC T0 S1SL1L1W1=%.2f S2SL1L1W37=%.2f | FTOF S1_1B_P30 toff_lr=%.2f rf=%.2f p2p=%.2f fadc=%.2f | EC S1U30 a0=%.2f a2=%.2f%n", t0Map[0][0][0][0], t0Map[1][0][2][1], fTlr[0][1][29], fTrf[0][1][29], fTp2p[0][1][29], fFadcL[0][1][29], eA0[0][0][29], eA2[0][0][29]);
        w.writeTo(outPath);
        cp.disconnect();
    }
}
