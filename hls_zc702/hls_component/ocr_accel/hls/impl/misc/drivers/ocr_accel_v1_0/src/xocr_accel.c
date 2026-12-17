// ==============================================================
// Vitis HLS - High-Level Synthesis from C, C++ and OpenCL v2025.2 (64-bit)
// Tool Version Limit: 2025.11
// Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
// Copyright 2022-2025 Advanced Micro Devices, Inc. All Rights Reserved.
// 
// ==============================================================
/***************************** Include Files *********************************/
#include "xocr_accel.h"

/************************** Function Implementation *************************/
#ifndef __linux__
int XOcr_accel_CfgInitialize(XOcr_accel *InstancePtr, XOcr_accel_Config *ConfigPtr) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(ConfigPtr != NULL);

    InstancePtr->Ctrl_BaseAddress = ConfigPtr->Ctrl_BaseAddress;
    InstancePtr->IsReady = XIL_COMPONENT_IS_READY;

    return XST_SUCCESS;
}
#endif

void XOcr_accel_Start(XOcr_accel *InstancePtr) {
    u32 Data;

    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XOcr_accel_ReadReg(InstancePtr->Ctrl_BaseAddress, XOCR_ACCEL_CTRL_ADDR_AP_CTRL) & 0x80;
    XOcr_accel_WriteReg(InstancePtr->Ctrl_BaseAddress, XOCR_ACCEL_CTRL_ADDR_AP_CTRL, Data | 0x01);
}

u32 XOcr_accel_IsDone(XOcr_accel *InstancePtr) {
    u32 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XOcr_accel_ReadReg(InstancePtr->Ctrl_BaseAddress, XOCR_ACCEL_CTRL_ADDR_AP_CTRL);
    return (Data >> 1) & 0x1;
}

u32 XOcr_accel_IsIdle(XOcr_accel *InstancePtr) {
    u32 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XOcr_accel_ReadReg(InstancePtr->Ctrl_BaseAddress, XOCR_ACCEL_CTRL_ADDR_AP_CTRL);
    return (Data >> 2) & 0x1;
}

u32 XOcr_accel_IsReady(XOcr_accel *InstancePtr) {
    u32 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XOcr_accel_ReadReg(InstancePtr->Ctrl_BaseAddress, XOCR_ACCEL_CTRL_ADDR_AP_CTRL);
    // check ap_start to see if the pcore is ready for next input
    return !(Data & 0x1);
}

void XOcr_accel_EnableAutoRestart(XOcr_accel *InstancePtr) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XOcr_accel_WriteReg(InstancePtr->Ctrl_BaseAddress, XOCR_ACCEL_CTRL_ADDR_AP_CTRL, 0x80);
}

void XOcr_accel_DisableAutoRestart(XOcr_accel *InstancePtr) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XOcr_accel_WriteReg(InstancePtr->Ctrl_BaseAddress, XOCR_ACCEL_CTRL_ADDR_AP_CTRL, 0);
}

void XOcr_accel_InterruptGlobalEnable(XOcr_accel *InstancePtr) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XOcr_accel_WriteReg(InstancePtr->Ctrl_BaseAddress, XOCR_ACCEL_CTRL_ADDR_GIE, 1);
}

void XOcr_accel_InterruptGlobalDisable(XOcr_accel *InstancePtr) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XOcr_accel_WriteReg(InstancePtr->Ctrl_BaseAddress, XOCR_ACCEL_CTRL_ADDR_GIE, 0);
}

void XOcr_accel_InterruptEnable(XOcr_accel *InstancePtr, u32 Mask) {
    u32 Register;

    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Register =  XOcr_accel_ReadReg(InstancePtr->Ctrl_BaseAddress, XOCR_ACCEL_CTRL_ADDR_IER);
    XOcr_accel_WriteReg(InstancePtr->Ctrl_BaseAddress, XOCR_ACCEL_CTRL_ADDR_IER, Register | Mask);
}

void XOcr_accel_InterruptDisable(XOcr_accel *InstancePtr, u32 Mask) {
    u32 Register;

    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Register =  XOcr_accel_ReadReg(InstancePtr->Ctrl_BaseAddress, XOCR_ACCEL_CTRL_ADDR_IER);
    XOcr_accel_WriteReg(InstancePtr->Ctrl_BaseAddress, XOCR_ACCEL_CTRL_ADDR_IER, Register & (~Mask));
}

void XOcr_accel_InterruptClear(XOcr_accel *InstancePtr, u32 Mask) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XOcr_accel_WriteReg(InstancePtr->Ctrl_BaseAddress, XOCR_ACCEL_CTRL_ADDR_ISR, Mask);
}

u32 XOcr_accel_InterruptGetEnabled(XOcr_accel *InstancePtr) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    return XOcr_accel_ReadReg(InstancePtr->Ctrl_BaseAddress, XOCR_ACCEL_CTRL_ADDR_IER);
}

u32 XOcr_accel_InterruptGetStatus(XOcr_accel *InstancePtr) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    return XOcr_accel_ReadReg(InstancePtr->Ctrl_BaseAddress, XOCR_ACCEL_CTRL_ADDR_ISR);
}

