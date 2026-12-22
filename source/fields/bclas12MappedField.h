#ifndef CLAS12BINARYMAPPED_FIELD_H
#define CLAS12BINARYMAPPED_FIELD_H 1

#include "G4MagneticField.hh"

extern "C" {
#include "magfield.h"
#include "magfieldio.h"
#include "munittest.h"
#include "magfieldutil.h"
}

#include <vector>
#include <string>
#include <iostream>
#include <cmath>
using namespace std;

class gclas12BinaryMappedField : public G4MagneticField
{
public:
	gclas12BinaryMappedField(string identity): identifier(identity) {
		mapOrigin[0]   = 0;
		mapOrigin[1]   = 0;
		mapOrigin[2]   = 0;
		mapRotation[0] = 0;
		mapRotation[1] = 0;
		mapRotation[2] = 0;
		scaleFactor    = 1;
		interpolation  = "linear";
		verbosity      = 0;
		solenoidPtr    = nullptr;
		torusPtr       = nullptr;
		combinedValuePtr = nullptr;
		fastReady      = false;
	}
	~gclas12BinaryMappedField(){;}
	
	int verbosity;
	string identifier;

	double mapOrigin[3];
	double mapRotation[3];
	double scaleFactor;
	string interpolation;
	string unit;

	void GetFieldValue( const double x[3], double *Bfield) const;

	string solenoidMapFileName;
	string torusMapFileName;

	MagneticFieldPtr solenoidPtr;
	MagneticFieldPtr torusPtr;
	FieldValuePtr combinedValuePtr;

	double sinAlpha, cosAlhpa;
	double sinBeta, cosBeta;
	double sinGamma, cosGamma;

	void initializeMap();
	void prepareFastCache();
	void RotateField( double *Bfield) const;
	void defineNamesAndType(string field_dir);

	// Fast cached flat-grid metadata (thread-safe, zero mutable state in GetFieldValue)
	bool fastReady = false;
	bool hasRotation = false;
	bool useInterp = true;

	// Solenoid 2D (rho, z) cache
	bool   solValid = false;
	double solShiftX = 0, solShiftY = 0, solShiftZ = 0;
	double solRhoMin = 0, solRhoMax = 0, solRhoMin2 = 0, solRhoMax2 = 0, solInvDRho = 0;
	double solZMin = 0, solZMax = 0, solInvDZ = 0;
	int    solNRho = 0, solNZ = 0;
	double solScale = 0;
	const FieldValue* solData = nullptr;

	// Torus 3D (phi, rho, z) cache
	bool   torValid = false;
	bool   torSymm = false;
	double torShiftX = 0, torShiftY = 0, torShiftZ = 0;
	double torPhiMin = 0, torPhiMax = 0, torInvDPhi = 0;
	double torRhoMin = 0, torRhoMax = 0, torRhoMin2 = 0, torRhoMax2 = 0, torInvDRho = 0;
	double torZMin = 0, torZMax = 0, torInvDZ = 0;
	int    torNPhi = 0, torNRho = 0, torNZ = 0, torN23 = 0;
	double torScale = 0;
	const FieldValue* torData = nullptr;

	inline double yRotX(double *Bfield) const { return  Bfield[1] * cosAlhpa + Bfield[2] * sinAlpha; }
	inline double zRotX(double *Bfield) const { return -Bfield[1] * sinAlpha + Bfield[2] * cosAlhpa; }
	inline double xRotY(double *Bfield) const { return  Bfield[0] * cosBeta  - Bfield[2] * sinBeta;  }
	inline double zRotY(double *Bfield) const { return  Bfield[0] * sinBeta  + Bfield[2] * cosBeta;  }
	inline double xRotZ(double *Bfield) const { return  Bfield[0] * cosGamma + Bfield[1] * sinGamma; }
	inline double yRotZ(double *Bfield) const { return -Bfield[0] * sinGamma + Bfield[1] * cosGamma; }
};

#endif
