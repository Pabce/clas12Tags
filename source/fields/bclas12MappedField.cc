#include "bclas12MappedField.h"
#include "gemcOptions.h"
#include "warp_profiler.h"

#include "CLHEP/Units/PhysicalConstants.h"
using namespace CLHEP;

#include <cmath>
#include <cstdlib>

namespace {
constexpr double kInvCm       = 1.0 / cm;
constexpr double kRadToDeg    = 180.0 / 3.14159265358979323846;
constexpr double kTan30       = 0.57735026918962576451; // 1/sqrt(3)
constexpr double kCos60       = 0.5;
constexpr double kSin60       = 0.86602540378443864676; // sqrt(3)/2

// Minimax polynomial for atan(u) on |u| <= 1/sqrt(3) = 0.57735 (max error < 3e-11 rad)
static inline double fast_atan_small(double u) {
	double u2 = u * u;
	return u * (1.0 + u2 * (-0.3333333329737065 + u2 * (0.1999999749697903
	          + u2 * (-0.1428561731531667 + u2 * (0.1110924886353629
	          + u2 * (-0.0905248914328188 + u2 * (0.0736885478735804
	          + u2 * (-0.0497045491292241 + u2 * 0.0176090813536410))))))));
}
} // namespace

void gclas12BinaryMappedField::prepareFastCache() {
	hasRotation = (mapRotation[0] != 0.0 || mapRotation[1] != 0.0 || mapRotation[2] != 0.0);
	useInterp   = (interpolation != "none");

	solValid = false;
	if (solenoidPtr && solenoidPtr->fieldValues && solenoidPtr->rhoGridPtr && solenoidPtr->zGridPtr) {
		solShiftX  = solenoidPtr->shiftX;
		solShiftY  = solenoidPtr->shiftY;
		solShiftZ  = solenoidPtr->shiftZ;
		solRhoMin  = solenoidPtr->rhoGridPtr->minVal;
		solRhoMax  = solenoidPtr->rhoGridPtr->maxVal;
		solRhoMin2 = solRhoMin * solRhoMin;
		solRhoMax2 = solRhoMax * solRhoMax;
		solInvDRho = 1.0 / solenoidPtr->rhoGridPtr->delta;
		solZMin    = solenoidPtr->zGridPtr->minVal;
		solZMax    = solenoidPtr->zGridPtr->maxVal;
		solInvDZ   = 1.0 / solenoidPtr->zGridPtr->delta;
		solNRho    = (int)solenoidPtr->rhoGridPtr->numPoints;
		solNZ      = (int)solenoidPtr->zGridPtr->numPoints;
		solScale   = solenoidPtr->scale;
		solData    = solenoidPtr->fieldValues;
		solValid   = (solNRho >= 2 && solNZ >= 2);
	}

	torValid = false;
	if (torusPtr && torusPtr->fieldValues && torusPtr->phiGridPtr && torusPtr->rhoGridPtr && torusPtr->zGridPtr) {
		torSymm    = torusPtr->symmetric;
		torShiftX  = torusPtr->shiftX;
		torShiftY  = torusPtr->shiftY;
		torShiftZ  = torusPtr->shiftZ;
		torPhiMin  = torusPtr->phiGridPtr->minVal;
		torPhiMax  = torusPtr->phiGridPtr->maxVal;
		torInvDPhi = 1.0 / torusPtr->phiGridPtr->delta;
		torRhoMin  = torusPtr->rhoGridPtr->minVal;
		torRhoMax  = torusPtr->rhoGridPtr->maxVal;
		torRhoMin2 = torRhoMin * torRhoMin;
		torRhoMax2 = torRhoMax * torRhoMax;
		torInvDRho = 1.0 / torusPtr->rhoGridPtr->delta;
		torZMin    = torusPtr->zGridPtr->minVal;
		torZMax    = torusPtr->zGridPtr->maxVal;
		torInvDZ   = 1.0 / torusPtr->zGridPtr->delta;
		torNPhi    = (int)torusPtr->phiGridPtr->numPoints;
		torNRho    = (int)torusPtr->rhoGridPtr->numPoints;
		torNZ      = (int)torusPtr->zGridPtr->numPoints;
		torN23     = (int)torusPtr->N23;
		torScale   = torusPtr->scale;
		torData    = torusPtr->fieldValues;
		torValid   = (torNPhi >= 2 && torNRho >= 2 && torNZ >= 2);
	}

	fastReady = (solValid || torValid) && (std::getenv("WARP_STOCK_FIELD") == nullptr);

	// Self-verify against reference cMag on 1000 deterministic points spanning solenoid + torus
	if (fastReady && combinedValuePtr) {
		double maxErr = 0.0;
		unsigned int rng = 123456789u;
		auto nextU = [&]() {
			rng = rng * 1664525u + 1013904223u;
			return (double)(rng & 0x00FFFFFFu) / (double)0x01000000u;
		};
		for (int i = 0; i < 1000; ++i) {
			double pt[3];
			if (i < 500) {
				// Solenoid region
				pt[0] = (nextU() * 240.0 - 120.0) * cm;
				pt[1] = (nextU() * 240.0 - 120.0) * cm;
				pt[2] = (nextU() * 400.0 - 150.0) * cm;
			} else {
				// Torus region
				pt[0] = (nextU() * 800.0 - 400.0) * cm;
				pt[1] = (nextU() * 800.0 - 400.0) * cm;
				pt[2] = (nextU() * 550.0 + 100.0) * cm;
			}
			double bFast[3] = {0, 0, 0};
			GetFieldValue(pt, bFast);
			double rp[3] = {(pt[0] - mapOrigin[0])*kInvCm, (pt[1] - mapOrigin[1])*kInvCm, (pt[2] - mapOrigin[2])*kInvCm};
			getCompositeFieldValue(combinedValuePtr, rp[0], rp[1], rp[2], torusPtr, solenoidPtr);
			double bRef[3] = {combinedValuePtr->b1 * kilogauss, combinedValuePtr->b2 * kilogauss, combinedValuePtr->b3 * kilogauss};
			if (hasRotation) RotateField(bRef);
			for (int k = 0; k < 3; ++k) {
				double e = std::fabs(bFast[k] - bRef[k]) / kilogauss;
				if (e > maxErr) maxErr = e;
			}
		}
		cout << "  > [WarpMagField] Fast flat trig-free field cache ready (1000-pt max err vs cMag = " << maxErr << " kG)" << endl;
	}
}

void gclas12BinaryMappedField::GetFieldValue(const double x[3], double *bField) const
{
	auto& wp = WarpProfiler::instance();
	uint64_t t0_f = __builtin_expect(wp.enabled, 0) ? WarpProfiler::now_ns() : 0;

	if (__builtin_expect(!fastReady, 0)) {
		bField[0] = bField[1] = bField[2] = 0.0;
		double rpoint[3] = {(x[0] - mapOrigin[0])/cm, (x[1] - mapOrigin[1])/cm, (x[2] - mapOrigin[2])/cm};
		getCompositeFieldValue(combinedValuePtr, rpoint[0], rpoint[1], rpoint[2], torusPtr, solenoidPtr);
		bField[0] = combinedValuePtr->b1 * kilogauss;
		bField[1] = combinedValuePtr->b2 * kilogauss;
		bField[2] = combinedValuePtr->b3 * kilogauss;
		if (hasRotation) RotateField(bField);
		return;
	}

	const double rx = (x[0] - mapOrigin[0]) * kInvCm;
	const double ry = (x[1] - mapOrigin[1]) * kInvCm;
	const double rz = (x[2] - mapOrigin[2]) * kInvCm;

	double bx = 0.0, by = 0.0, bz = 0.0;

	// 1. Torus (3D symmetric or full)
	if (torValid) {
		const double zt = rz - torShiftZ;
		if (zt >= torZMin && zt < torZMax) {
			const double xt = rx - torShiftX;
			const double yt = ry - torShiftY;
			const double rho2 = xt * xt + yt * yt;
			if (rho2 >= torRhoMin2 && rho2 < torRhoMax2) {
				const double rho = std::sqrt(rho2);
				double relPhiAbs = 0.0;
				bool flip = false;
				int sector = 1; // 1..6

				if (torSymm) {
					// Branch-minimal 6-sector fold into sector 1 [-30, +30] deg (ZERO atan2/sin/cos!)
					double ux = xt, uy = yt;
					// Determine sector by checking sign of x, y and |y| <= |x|/sqrt(3)
					if (xt >= 0.0 && std::fabs(yt) <= xt * kTan30) {
						sector = 1; // rot 0
					} else if (xt < 0.0 && std::fabs(yt) <= (-xt) * kTan30) {
						sector = 4; // rot -180: ux = -xt, uy = -yt
						ux = -xt; uy = -yt;
					} else if (yt > 0.0) {
						if (xt >= 0.0) {
							sector = 2; // rot -60
							ux =  xt * kCos60 + yt * kSin60;
							uy = -xt * kSin60 + yt * kCos60;
						} else {
							sector = 3; // rot -120
							ux = -xt * kCos60 + yt * kSin60;
							uy = -xt * kSin60 - yt * kCos60;
						}
					} else {
						if (xt < 0.0) {
							sector = 5; // rot -240 (+120)
							ux = -xt * kCos60 - yt * kSin60;
							uy =  xt * kSin60 - yt * kCos60;
						} else {
							sector = 6; // rot -300 (+60)
							ux =  xt * kCos60 - yt * kSin60;
							uy =  xt * kSin60 + yt * kCos60;
						}
					}
					double relPhiDeg = (ux > 1e-15) ? (fast_atan_small(uy / ux) * kRadToDeg) : 0.0;
					if (relPhiDeg < 0.0) {
						flip = true;
						relPhiAbs = -relPhiDeg;
					} else {
						relPhiAbs = relPhiDeg;
					}
					if (relPhiAbs > torPhiMax) relPhiAbs = torPhiMax;
				} else {
					double phiDeg = std::atan2(yt, xt) * kRadToDeg;
					if (phiDeg < 0.0) phiDeg += 360.0;
					relPhiAbs = phiDeg;
				}

				const double fP = (relPhiAbs - torPhiMin) * torInvDPhi;
				const double fR = (rho - torRhoMin) * torInvDRho;
				const double fZ = (zt - torZMin) * torInvDZ;

				int iP = (int)fP; if (iP < 0) iP = 0; else if (iP > torNPhi - 2) iP = torNPhi - 2;
				int iR = (int)fR; if (iR < 0) iR = 0; else if (iR > torNRho - 2) iR = torNRho - 2;
				int iZ = (int)fZ; if (iZ < 0) iZ = 0; else if (iZ > torNZ   - 2) iZ = torNZ   - 2;

				const int base = iP * torN23 + iR * torNZ + iZ;
				double tb1, tb2, tb3;

				if (__builtin_expect(useInterp, 1)) {
					const double dp = fP - iP, gp = 1.0 - dp;
					const double dr = fR - iR, gr = 1.0 - dr;
					const double dz = fZ - iZ, gz = 1.0 - dz;

					const double a000 = gp * gr * gz;
					const double a001 = gp * gr * dz;
					const double a010 = gp * dr * gz;
					const double a011 = gp * dr * dz;
					const double a100 = dp * gr * gz;
					const double a101 = dp * gr * dz;
					const double a110 = dp * dr * gz;
					const double a111 = dp * dr * dz;

					const FieldValue& v000 = torData[base];
					const FieldValue& v001 = torData[base + 1];
					const FieldValue& v010 = torData[base + torNZ];
					const FieldValue& v011 = torData[base + torNZ + 1];
					const FieldValue& v100 = torData[base + torN23];
					const FieldValue& v101 = torData[base + torN23 + 1];
					const FieldValue& v110 = torData[base + torN23 + torNZ];
					const FieldValue& v111 = torData[base + torN23 + torNZ + 1];

					tb1 = v000.b1*a000 + v001.b1*a001 + v010.b1*a010 + v011.b1*a011
					    + v100.b1*a100 + v101.b1*a101 + v110.b1*a110 + v111.b1*a111;
					tb2 = v000.b2*a000 + v001.b2*a001 + v010.b2*a010 + v011.b2*a011
					    + v100.b2*a100 + v101.b2*a101 + v110.b2*a110 + v111.b2*a111;
					tb3 = v000.b3*a000 + v001.b3*a001 + v010.b3*a010 + v011.b3*a011
					    + v100.b3*a100 + v101.b3*a101 + v110.b3*a110 + v111.b3*a111;
				} else {
					const int off = ((fP - iP) > 0.5 ? torN23 : 0) + ((fR - iR) > 0.5 ? torNZ : 0) + ((fZ - iZ) > 0.5 ? 1 : 0);
					const FieldValue& v = torData[base + off];
					tb1 = v.b1; tb2 = v.b2; tb3 = v.b3;
				}

				if (torSymm) {
					if (flip) {
						tb1 = -tb1;
						tb3 = -tb3;
					}
					// Rotate from sector 1 back to physical sector
					switch (sector) {
						case 2: { double x1 = tb1*kCos60 - tb2*kSin60; double y1 = tb1*kSin60 + tb2*kCos60; tb1 = x1; tb2 = y1; break; }
						case 3: { double x1 = -tb1*kCos60 - tb2*kSin60; double y1 = tb1*kSin60 - tb2*kCos60; tb1 = x1; tb2 = y1; break; }
						case 4: { tb1 = -tb1; tb2 = -tb2; break; }
						case 5: { double x1 = -tb1*kCos60 + tb2*kSin60; double y1 = -tb1*kSin60 - tb2*kCos60; tb1 = x1; tb2 = y1; break; }
						case 6: { double x1 = tb1*kCos60 + tb2*kSin60; double y1 = -tb1*kSin60 + tb2*kCos60; tb1 = x1; tb2 = y1; break; }
						default: break;
					}
				}
				bx += tb1 * torScale;
				by += tb2 * torScale;
				bz += tb3 * torScale;
			}
		}
	}

	// 2. Solenoid (2D axisymmetric: ZERO atan2, ZERO sin, ZERO cos!)
	if (solValid) {
		const double zs = rz - solShiftZ;
		if (zs >= solZMin && zs < solZMax) {
			const double xs = rx - solShiftX;
			const double ys = ry - solShiftY;
			const double rho2 = xs * xs + ys * ys;
			if (rho2 >= solRhoMin2 && rho2 < solRhoMax2) {
				const double rho = std::sqrt(rho2);
				const double fR = (rho - solRhoMin) * solInvDRho;
				const double fZ = (zs - solZMin) * solInvDZ;

				int iR = (int)fR; if (iR < 0) iR = 0; else if (iR > solNRho - 2) iR = solNRho - 2;
				int iZ = (int)fZ; if (iZ < 0) iZ = 0; else if (iZ > solNZ   - 2) iZ = solNZ   - 2;

				const int base = iR * solNZ + iZ;
				double bRho, bZ;
				if (__builtin_expect(useInterp, 1)) {
					const double dr = fR - iR, gr = 1.0 - dr;
					const double dz = fZ - iZ, gz = 1.0 - dz;
					const double a00 = gr * gz, a01 = gr * dz, a10 = dr * gz, a11 = dr * dz;
					const FieldValue& v00 = solData[base];
					const FieldValue& v01 = solData[base + 1];
					const FieldValue& v10 = solData[base + solNZ];
					const FieldValue& v11 = solData[base + solNZ + 1];
					bRho = v00.b2*a00 + v01.b2*a01 + v10.b2*a10 + v11.b2*a11;
					bZ   = v00.b3*a00 + v01.b3*a01 + v10.b3*a10 + v11.b3*a11;
				} else {
					const int off = ((fR - iR) >= 0.5 ? solNZ : 0) + ((fZ - iZ) >= 0.5 ? 1 : 0);
					const FieldValue& v = solData[base + off];
					bRho = v.b2;
					bZ   = v.b3;
				}
				const double sBRho = bRho * solScale;
				if (rho > 1e-12) {
					const double invR = 1.0 / rho;
					bx += sBRho * xs * invR;
					by += sBRho * ys * invR;
				} else {
					bx += sBRho;
				}
				bz += bZ * solScale;
			}
		}
	}

	bField[0] = bx * kilogauss;
	bField[1] = by * kilogauss;
	bField[2] = bz * kilogauss;

	if (__builtin_expect(hasRotation, 0)) {
		RotateField(bField);
	}

	if (__builtin_expect(wp.enabled, 0)) {
		wp.field_calls++;
		wp.field_ns += (WarpProfiler::now_ns() - t0_f);
		if (bx != 0.0 || by != 0.0 || bz != 0.0) wp.field_nonzero++;
	}
}

void gclas12BinaryMappedField::RotateField( double *Bfield) const {
	if(mapRotation[0] != 0) {
		double yPrime = yRotX(Bfield);
		double zPrime = zRotX(Bfield);
		Bfield[1] = yPrime;
		Bfield[2] = zPrime;
	}
	if(mapRotation[1] != 0) {
		double xPrime = xRotY(Bfield);
		double zPrime = zRotY(Bfield);
		Bfield[0] = xPrime;
		Bfield[2] = zPrime;
	}
	if(mapRotation[2] != 0) {
		double xPrime = xRotZ(Bfield);
		double yPrime = yRotZ(Bfield);
		Bfield[0] = xPrime;
		Bfield[1] = yPrime;
	}
}

void gclas12BinaryMappedField::initializeMap() {
	sinAlpha = sin(mapRotation[0]);
	cosAlhpa = cos(mapRotation[0]);
	sinBeta = sin(mapRotation[1]);
	cosBeta = cos(mapRotation[1]);
	sinGamma = sin(mapRotation[2]);
	cosGamma = cos(mapRotation[2]);
}

void gclas12BinaryMappedField::defineNamesAndType(string field_dir) {
	stringstream combined_mapnames(identifier);
	string temps;
	getline(combined_mapnames, temps, ':');
	solenoidMapFileName = field_dir + "/" + temps + ".dat";
	getline(combined_mapnames, temps, ':');
	torusMapFileName = field_dir + "/" + temps + ".dat";
	cout << " > Solenoid binary map name: " << solenoidMapFileName << endl;
	cout << " > Torus binary map name: "    << torusMapFileName << endl;
}
