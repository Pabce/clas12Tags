#ifndef WARP_ECAL_FAST_SIM_MODEL_H
#define WARP_ECAL_FAST_SIM_MODEL_H 1

#include "G4VFastSimulationModel.hh"
#include "G4FastTrack.hh"
#include "G4FastStep.hh"
#include "G4Electron.hh"
#include "G4Positron.hh"
#include "G4Gamma.hh"
#include "G4LogicalVolume.hh"
#include "G4VPhysicalVolume.hh"
#include "G4Navigator.hh"
#include "G4TransportationManager.hh"
#include "G4EventManager.hh"
#include "G4Event.hh"
#include "G4Trap.hh"
#include "Randomize.hh"
#include "CLHEP/Units/SystemOfUnits.h"

#include "sensitiveDetector.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

class WarpEcalFastSimModel : public G4VFastSimulationModel
{
public:
	WarpEcalFastSimModel(const G4String& name, G4Region* envelope, sensitiveDetector* ecalSD)
	: G4VFastSimulationModel(name, envelope), ecalSD_(ecalSD)
	{
		eMinusDef_ = G4Electron::ElectronDefinition();
		ePlusDef_  = G4Positron::PositronDefinition();
		gammaDef_  = G4Gamma::GammaDefinition();

		// Physics-calibrated Grindhammer-Peters parameters for CLAS12 PCAL + ECAL (Pb/Scintillator)
		// All env-tunable for rapid calibration sweeps!
		eMinMeV_       = envDouble("WARP_GFLASH_EMIN_MEV", 5.0);
		fSampPcal_     = envDouble("WARP_GFLASH_FSAMP_PCAL", 0.272);
		fSampEc_       = envDouble("WARP_GFLASH_FSAMP_EC",   0.269);
		x0PerPcalLay_  = envDouble("WARP_GFLASH_X0_PCAL",    0.446);  // 2.15mm Pb + 10mm scint + 0.5mm TiO2
		x0PerEcLay_    = envDouble("WARP_GFLASH_X0_EC",      0.448);  // 2.381mm Pb + 10mm scint
		tPcalFront_    = envDouble("WARP_GFLASH_T_PFRONT",   0.235);  // 4.0mm SS + foam
		tPcalBack_     = envDouble("WARP_GFLASH_T_PBACK",    0.235);  // 4.0mm SS + foam
		tEcFront_      = envDouble("WARP_GFLASH_T_EFRONT",   0.195);  // 3.175mm SS + foam
		ecEffMeV_      = envDouble("WARP_GFLASH_EC_MEV",     14.0);    // composite Pb/scint critical energy
		zEff_          = envDouble("WARP_GFLASH_ZEFF",       65.0);
		rmPcalMm_      = envDouble("WARP_GFLASH_RM_PCAL_MM", 24.0);
		rmEcMm_        = envDouble("WARP_GFLASH_RM_EC_MM",   24.0);
		tShiftE_       = envDouble("WARP_GFLASH_TSHIFT_E",  -1.18);   // T_mean = ln(y) + tShift
		tShiftG_       = envDouble("WARP_GFLASH_TSHIFT_G",  -0.90);   // after explicit conversion depth t_conv
		fanoMeV_       = envDouble("WARP_GFLASH_FANO_MEV",   0.80);    // per-layer sampling fluctuation scale
		fluctScale_    = envDouble("WARP_GFLASH_FLUCT",      1.00);    // shower-to-shower (lnT, lnA) scale
		rimMarginMm_   = envDouble("WARP_GFLASH_RIM_MM",   200.0);    // fall back to exact G4 within 15cm of PCAL/EC lateral rim

		std::cout << "  > [WarpGFlash] WarpEcalFastSimModel active: Emin=" << eMinMeV_
		          << " MeV, fSamp(PCAL/EC)=" << fSampPcal_ << "/" << fSampEc_
		          << ", X0/lay(PCAL/EC)=" << x0PerPcalLay_ << "/" << x0PerEcLay_
		          << ", RM(PCAL/EC)=" << rmPcalMm_ << "/" << rmEcMm_ << " mm" << std::endl;
	}

	virtual ~WarpEcalFastSimModel() {
		std::cout << "  > [WarpGFlash] Summary: pcalTrig=" << nPcalTrig_
		          << " ecTrig=" << nEcTrig_ << " carried=" << nCarry_
		          << " deposits=" << nDeposits_ << " missed=" << nMissed_ << std::endl;
		delete nav_;
	}

	virtual G4bool IsApplicable(const G4ParticleDefinition& p) override {
		return (&p == eMinusDef_ || &p == ePlusDef_ || &p == gammaDef_);
	}

	virtual G4bool ModelTrigger(const G4FastTrack& ft) override {
		if (!ecalSD_) return false;
		const G4Track* trk = ft.GetPrimaryTrack();
		if (!trk) return false;
		const double eKin = trk->GetKineticEnergy();
		if (eKin < eMinMeV_ * CLHEP::MeV) return false;

		const G4ThreeVector dir = ft.GetPrimaryTrackLocalDirection();
		if (dir.z() < 0.15) return false;

		const G4LogicalVolume* lv = ft.GetEnvelopeLogicalVolume();
		const MotherGeom* mg = getMotherGeom(lv);
		if (!mg || mg->zLayers.empty()) return false;

		const G4ThreeVector pos = ft.GetPrimaryTrackLocalPosition();
		// Already past the last active scintillator layer (e.g. punch-through exiting PCAL back face)
		if (pos.z() > mg->zLayers.back() + 6.0 * CLHEP::mm) return false;

		// Lateral rim guard: near calorimeter boundaries, Moliere spots clip outside the G4Trap
		// shifting reconstructed lv/lw inward; fall back to exact Geant4 showering in the rim.
		if (rimMarginMm_ > 0.0) {
			const G4VSolid* solid = ft.GetEnvelopeSolid();
			if (solid) {
				const double m = rimMarginMm_ * CLHEP::mm;
				const double zMid = 0.0;
				if (solid->Inside(G4ThreeVector(pos.x() + m, pos.y(), zMid)) != kInside ||
				    solid->Inside(G4ThreeVector(pos.x() - m, pos.y(), zMid)) != kInside ||
				    solid->Inside(G4ThreeVector(pos.x(), pos.y() + m, zMid)) != kInside ||
				    solid->Inside(G4ThreeVector(pos.x(), pos.y() - m, zMid)) != kInside) {
					return false;
				}
			}
		}

		syncEvent();
		const int tid = trk->GetTrackID();
		if (mg->isPcal) {
			if (donePcal_.count(tid)) return false;
		} else {
			if (doneEc_.count(tid)) return false;
		}
		return true;
	}

	virtual void DoIt(const G4FastTrack& ft, G4FastStep& fs) override {
		syncEvent();
		const G4Track* trk = ft.GetPrimaryTrack();
		const G4LogicalVolume* lv = ft.GetEnvelopeLogicalVolume();
		const MotherGeom* mg = getMotherGeom(lv);
		if (!mg || !ecalSD_) return;

		if (!nav_) {
			nav_ = new G4Navigator();
			nav_->SetWorldVolume(G4TransportationManager::GetTransportationManager()
			                         ->GetNavigatorForTracking()
			                         ->GetWorldVolume());
		}

		const int tid = trk->GetTrackID();
		const double eKinMeV = trk->GetKineticEnergy() / CLHEP::MeV;
		const bool isGamma = (trk->GetDefinition() == gammaDef_);
		const G4ThreeVector localPos = ft.GetPrimaryTrackLocalPosition();
		const G4ThreeVector localDir = ft.GetPrimaryTrackLocalDirection().unit();
		const double cosTh = std::max(0.15, localDir.z());
		const double invCos = 1.0 / cosTh;
		const G4AffineTransform& invT = *(ft.GetInverseAffineTransformation());
		const double t0 = trk->GetGlobalTime(); // ns
		constexpr double kC_mm_per_ns = 299.792458;

		// Determine or resume shower state
		ShowerState st;
		bool resumed = false;
		if (!mg->isPcal) {
			auto it = pcalCarry_.find(tid);
			if (it != pcalCarry_.end()) {
				st = it->second;
				pcalCarry_.erase(it);
				resumed = true; nCarry_++;
			}
		}

		const bool fromFront = (localPos.z() < mg->zLayers.front() - 10.0 * CLHEP::mm);
		double tCursor = 0.0;
		if (resumed) {
			tCursor = st.tAccum + (fromFront ? tEcFront_ * invCos : 0.0);
		} else {
			st = initShowerState(eKinMeV, isGamma);
			tCursor = fromFront ? ((mg->isPcal ? tPcalFront_ : tEcFront_) * invCos) : 0.0;
		}

		const double x0Lay   = (mg->isPcal ? x0PerPcalLay_ : x0PerEcLay_) * invCos;
		const double fSamp   = (mg->isPcal ? fSampPcal_    : fSampEc_);
		const double rmMm    = (mg->isPcal ? rmPcalMm_     : rmEcMm_);
		const double eOrig   = st.eOrigMeV;
		const double normGam = std::pow(st.beta, st.alpha) / std::tgamma(st.alpha);

		double fracBefore = gammaCDF(st.alpha, st.beta, std::max(0.0, tCursor - st.tConv));
		double totalFracHere = 0.0;
		bool firstNav = true;

		// Loop over scintillator layers ahead of localPos.z()
		const size_t nLay = mg->zLayers.size();
		for (size_t L = 0; L < nLay; ++L) {
			const double zL = mg->zLayers[L];
			if (zL < localPos.z() - 5.0 * CLHEP::mm) continue;

			// Layer 0 of a fresh calorimeter has only scintillator + half of lead 1 (~0.5*x0Lay)
			const double dtLay = (L == 0 && !resumed && fromFront) ? (0.55 * x0Lay) : x0Lay;
			const double tLo = tCursor;
			const double tHi = tCursor + dtLay;
			tCursor = tHi;

			const double uLo = std::max(0.0, tLo - st.tConv);
			const double uHi = std::max(0.0, tHi - st.tConv);
			if (uHi <= 1e-6) continue;

			// 3-point Simpson integration of Gamma PDF over [uLo, uHi]
			const double uMid = 0.5 * (uLo + uHi);
			const double fLo  = gammaPDF(uLo,  st.alpha, st.beta, normGam);
			const double fMid = gammaPDF(uMid, st.alpha, st.beta, normGam);
			const double fHi  = gammaPDF(uHi,  st.alpha, st.beta, normGam);
			double dFrac = (uHi - uLo) * (fLo + 4.0 * fMid + fHi) / 6.0;
			if (dFrac <= 1e-7) continue;
			totalFracHere += dFrac;

			double eLayMean = eOrig * fSamp * dFrac;
			if (eLayMean < 0.02) continue; // < 20 keV negligible

			// Per-layer sampling fluctuation (number of crossing MIP electrons ~ E / 2.0 MeV)
			double eLay = eLayMean;
			if (fanoMeV_ > 0.0) {
				const double sig = std::sqrt(fanoMeV_ * eLayMean);
				eLay = G4RandGauss::shoot(eLayMean, sig);
				if (eLay <= 0.01) continue;
			}

			// Shower center on this scintillator plane z = zL
			const double sL = (zL - localPos.z()) * invCos;
			if (sL < 0.0) continue;
			const G4ThreeVector centerL = localPos + localDir * sL;
			const double timeL = t0 + sL / kC_mm_per_ns;

			// Transverse Moliere profile parameters at scaled depth tau = uMid / T
			const double tau = std::min(3.5, uMid / std::max(0.5, st.T));
			const double rc = (0.14 + 0.24 * tau) * rmMm;
			const double rt = (0.85 + 0.75 * tau) * rmMm;
			const double pCore = std::max(0.30, 0.82 - 0.16 * tau);

			int nSpots = std::max(2, std::min(12, (int)(eLay / 1.5) + 2));
			const double eSpot = (eLay / (double)nSpots) * CLHEP::MeV;

			for (int k = 0; k < nSpots; ++k) {
				const double R = (G4UniformRand() < pCore) ? rc : rt;
				const double u = G4UniformRand();
				double r = R * std::sqrt(u / std::max(1e-4, 1.0 - u));
				if (r > 6.0 * rmMm) r = 6.0 * rmMm;
				const double phi = 2.0 * CLHEP::pi * G4UniformRand();

				const G4ThreeVector spotLocal(centerL.x() + r * std::cos(phi),
				                              centerL.y() + r * std::sin(phi),
				                              zL);
				const G4ThreeVector spotGlobal = invT.TransformPoint(spotLocal);
				G4VPhysicalVolume* pv = nav_->LocateGlobalPointAndSetup(spotGlobal, nullptr, false, !firstNav);
				firstNav = false;
				if (!pv) continue;
				const G4LogicalVolume* hitLV = pv->GetLogicalVolume();
				if (!hitLV || hitLV->GetSensitiveDetector() != ecalSD_) { nMissed_++; continue; }

				const G4ThreeVector stripLocal = nav_->GetGlobalToLocalTransform().TransformPoint(spotGlobal);
				ecalSD_->AddFastDeposit(pv, spotGlobal, stripLocal, eSpot, timeL, trk);
				nDeposits_++;
			}
		}

		// Mark done in this calorimeter so we never re-trigger
		if (mg->isPcal) {
			nPcalTrig_++;
			donePcal_.insert(tid);
			// Add back SS/foam thickness for PCAL -> ECAL continuation
			const double tExit = tCursor + tPcalBack_ * invCos;
			const double fracExit = std::min(1.0, fracBefore + totalFracHere +
			                                      gammaCDF_diff(st.alpha, st.beta,
			                                                    std::max(0.0, tCursor - st.tConv),
			                                                    std::max(0.0, tExit - st.tConv), normGam));
			const double eRemMeV = eOrig * std::max(0.0, 1.0 - fracExit);

			// Compute distance to PCAL mother exit along track
			const G4VSolid* solid = ft.GetEnvelopeSolid();
			const double distOut = solid ? solid->DistanceToOut(localPos, localDir) : 0.0;
			const double stepLen = distOut - 0.2 * CLHEP::mm;
			const G4ThreeVector exitLocal = localPos + localDir * std::max(0.0, stepLen);

			if (eRemMeV > 2.0 && stepLen > 0.5 * CLHEP::mm && exitLocal.z() > mg->zLayers.back() + 8.0 * CLHEP::mm) {
				st.tAccum = tExit;
				pcalCarry_[tid] = st;
				fs.ProposeTotalEnergyDeposited(std::max(0.0, eKinMeV - eRemMeV) * CLHEP::MeV);
				fs.ProposePrimaryTrackFinalPosition(exitLocal, true);
				fs.ProposePrimaryTrackFinalMomentumDirection(localDir, true);
				fs.ProposePrimaryTrackFinalKineticEnergy(eRemMeV * CLHEP::MeV);
				fs.ProposePrimaryTrackFinalTime(t0 + stepLen / kC_mm_per_ns);
				return;
			}
		} else {
			nEcTrig_++;
			doneEc_.insert(tid);
		}

		fs.KillPrimaryTrack();
		fs.ProposeTotalEnergyDeposited(eKinMeV * CLHEP::MeV);
	}

private:
	struct MotherGeom {
		bool isPcal = false;
		double zHalf = 0.0;
		std::vector<double> zLayers;
	};

	struct ShowerState {
		double eOrigMeV = 0.0;
		double T        = 2.0;
		double alpha    = 2.5;
		double beta     = 0.5;
		double tConv    = 0.0;
		double tAccum   = 0.0;
	};

	static double envDouble(const char* name, double defVal) {
		if (const char* v = std::getenv(name)) return std::atof(v);
		return defVal;
	}

	static inline double gammaPDF(double t, double a, double b, double norm) {
		if (t <= 1e-9) return (a <= 1.0) ? norm : 0.0;
		return norm * std::pow(t, a - 1.0) * std::exp(-b * t);
	}

	static inline double gammaCDF_diff(double a, double b, double t0, double t1, double norm) {
		if (t1 <= t0 + 1e-9) return 0.0;
		const double tm = 0.5 * (t0 + t1);
		return (t1 - t0) * (gammaPDF(t0, a, b, norm) + 4.0 * gammaPDF(tm, a, b, norm) + gammaPDF(t1, a, b, norm)) / 6.0;
	}

	// Fast numerical Gamma CDF on [0, t] (only called once at PCAL exit / ECAL entry)
	static double gammaCDF(double a, double b, double t) {
		if (t <= 1e-9) return 0.0;
		const double norm = std::pow(b, a) / std::tgamma(a);
		const int N = 16;
		const double h = t / N;
		double sum = gammaPDF(0.0, a, b, norm) + gammaPDF(t, a, b, norm);
		for (int i = 1; i < N; ++i) {
			sum += (i & 1 ? 4.0 : 2.0) * gammaPDF(i * h, a, b, norm);
		}
		return std::min(1.0, sum * h / 3.0);
	}

	ShowerState initShowerState(double eMeV, bool isGamma) const {
		ShowerState st;
		st.eOrigMeV = eMeV;
		const double y = std::max(1.5, eMeV / ecEffMeV_);
		const double lny = std::log(y);

		const double tMean = std::max(0.45, lny + (isGamma ? tShiftG_ : tShiftE_));
		const double aMean = std::max(1.25, 0.21 + (0.492 + 2.38 / zEff_) * lny);

		double sigLnT = 1.0 / std::max(2.2, -1.4 + 1.26 * lny);
		double sigLnA = 1.0 / std::max(1.8, -0.58 + 0.86 * lny);
		sigLnT = std::min(0.32, std::max(0.10, sigLnT)) * fluctScale_;
		sigLnA = std::min(0.40, std::max(0.12, sigLnA)) * fluctScale_;
		const double rho = std::min(0.85, std::max(0.30, 0.705 - 0.023 * lny));

		const double z1 = G4RandGauss::shoot(0.0, 1.0);
		const double z2 = G4RandGauss::shoot(0.0, 1.0);
		st.T     = std::max(0.35, tMean * std::exp(sigLnT * z1));
		st.alpha = std::max(1.15, aMean * std::exp(sigLnA * (rho * z1 + std::sqrt(1.0 - rho * rho) * z2)));
		st.beta  = std::min(1.25, std::max(0.22, (st.alpha - 1.0) / st.T));

		if (isGamma) {
			const double u = std::max(1e-9, G4UniformRand());
			st.tConv = -std::log(u) * (9.0 / 7.0);
		} else {
			st.tConv = 0.0;
		}
		st.tAccum = 0.0;
		return st;
	}

	const MotherGeom* getMotherGeom(const G4LogicalVolume* lv) {
		if (!lv) return nullptr;
		auto it = geomCache_.find(lv);
		if (it != geomCache_.end()) return &it->second;

		MotherGeom mg;
		const std::string& nm = lv->GetName();
		if (nm.rfind("pcal_s", 0) == 0) {
			mg.isPcal = true;
		} else if (nm.rfind("ec_s", 0) == 0) {
			mg.isPcal = false;
		} else {
			return nullptr;
		}
		if (const auto* trap = dynamic_cast<const G4Trap*>(lv->GetSolid())) {
			mg.zHalf = trap->GetZHalfLength();
		}
		const int nd = lv->GetNoDaughters();
		for (int i = 0; i < nd; ++i) {
			const G4VPhysicalVolume* dpv = lv->GetDaughter(i);
			if (!dpv) continue;
			const std::string& dn = dpv->GetName();
			if (dn.find("scintillator") != std::string::npos) {
				mg.zLayers.push_back(dpv->GetTranslation().z());
			}
		}
		std::sort(mg.zLayers.begin(), mg.zLayers.end());
		return &geomCache_.emplace(lv, std::move(mg)).first->second;
	}

	inline void syncEvent() {
		const G4Event* ev = G4EventManager::GetEventManager()->GetConstCurrentEvent();
		const int eid = ev ? ev->GetEventID() : -1;
		if (eid != lastEventId_) {
			lastEventId_ = eid;
			pcalCarry_.clear();
			donePcal_.clear();
			doneEc_.clear();
		}
	}

	sensitiveDetector* ecalSD_ = nullptr;
	G4Navigator* nav_ = nullptr;
	const G4ParticleDefinition* eMinusDef_ = nullptr;
	const G4ParticleDefinition* ePlusDef_  = nullptr;
	const G4ParticleDefinition* gammaDef_  = nullptr;

	double eMinMeV_, fSampPcal_, fSampEc_, x0PerPcalLay_, x0PerEcLay_;
	double tPcalFront_, tPcalBack_, tEcFront_, ecEffMeV_, zEff_;
	double rmPcalMm_, rmEcMm_, tShiftE_, tShiftG_, fanoMeV_, fluctScale_, rimMarginMm_;

	uint64_t nPcalTrig_ = 0, nEcTrig_ = 0, nCarry_ = 0, nDeposits_ = 0, nMissed_ = 0;
	int lastEventId_ = -999999;
	std::unordered_map<const G4LogicalVolume*, MotherGeom> geomCache_;
	std::unordered_map<int, ShowerState> pcalCarry_;
	std::unordered_set<int> donePcal_;
	std::unordered_set<int> doneEc_;
};

#endif
