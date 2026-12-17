// ==============================================================
// Vitis HLS - High-Level Synthesis from C, C++ and OpenCL v2025.2 (64-bit)
// Tool Version Limit: 2025.11
// Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
// Copyright 2022-2025 Advanced Micro Devices, Inc. All Rights Reserved.
// 
// ==============================================================
#ifndef __linux__

#include "xstatus.h"
#ifdef SDT
#include "xparameters.h"
#endif
#include "xocr_accel.h"

extern XOcr_accel_Config XOcr_accel_ConfigTable[];

#ifdef SDT
XOcr_accel_Config *XOcr_accel_LookupConfig(UINTPTR BaseAddress) {
	XOcr_accel_Config *ConfigPtr = NULL;

	int Index;

	for (Index = (u32)0x0; XOcr_accel_ConfigTable[Index].Name != NULL; Index++) {
		if (!BaseAddress || XOcr_accel_ConfigTable[Index].Ctrl_BaseAddress == BaseAddress) {
			ConfigPtr = &XOcr_accel_ConfigTable[Index];
			break;
		}
	}

	return ConfigPtr;
}

int XOcr_accel_Initialize(XOcr_accel *InstancePtr, UINTPTR BaseAddress) {
	XOcr_accel_Config *ConfigPtr;

	Xil_AssertNonvoid(InstancePtr != NULL);

	ConfigPtr = XOcr_accel_LookupConfig(BaseAddress);
	if (ConfigPtr == NULL) {
		InstancePtr->IsReady = 0;
		return (XST_DEVICE_NOT_FOUND);
	}

	return XOcr_accel_CfgInitialize(InstancePtr, ConfigPtr);
}
#else
XOcr_accel_Config *XOcr_accel_LookupConfig(u16 DeviceId) {
	XOcr_accel_Config *ConfigPtr = NULL;

	int Index;

	for (Index = 0; Index < XPAR_XOCR_ACCEL_NUM_INSTANCES; Index++) {
		if (XOcr_accel_ConfigTable[Index].DeviceId == DeviceId) {
			ConfigPtr = &XOcr_accel_ConfigTable[Index];
			break;
		}
	}

	return ConfigPtr;
}

int XOcr_accel_Initialize(XOcr_accel *InstancePtr, u16 DeviceId) {
	XOcr_accel_Config *ConfigPtr;

	Xil_AssertNonvoid(InstancePtr != NULL);

	ConfigPtr = XOcr_accel_LookupConfig(DeviceId);
	if (ConfigPtr == NULL) {
		InstancePtr->IsReady = 0;
		return (XST_DEVICE_NOT_FOUND);
	}

	return XOcr_accel_CfgInitialize(InstancePtr, ConfigPtr);
}
#endif

#endif

