set moduleName ocr_accel_Pipeline_VITIS_LOOP_133_18
set isTopModule 0
set isCombinational 0
set isDatapathOnly 0
set isPipelined 1
set isPipelined_legacy 1
set pipeline_type loop_auto_rewind
set FunctionProtocol ap_ctrl_hs
set restart_counter_num 0
set isOneStateSeq 0
set ProfileFlag 0
set StallSigGenFlag 0
set isEnableWaveformDebug 1
set hasInterrupt 0
set DLRegFirstOffset 0
set DLRegItemOffset 0
set svuvm_can_support 1
set cdfgNum 8
set C_modelName {ocr_accel_Pipeline_VITIS_LOOP_133_18}
set C_modelType { void 0 }
set ap_memory_interface_dict [dict create]
dict set ap_memory_interface_dict fc1_out { MEM_WIDTH 7 MEM_SIZE 128 MASTER_TYPE BRAM_CTRL MEM_ADDRESS_MODE WORD_ADDRESS PACKAGE_IO port READ_LATENCY 1 }
set C_modelArgList {
	{ sext_ln132 int 12 regular  }
	{ fc1_out int 7 regular {array 128 { 1 3 } 1 1 }  }
	{ shl_ln5 int 13 regular  }
	{ acc_4_out int 22 regular {pointer 1}  }
}
set hasAXIMCache 0
set l_AXIML2Cache [list]
set AXIMCacheInstDict [dict create]
set C_modelArgMapList {[ 
	{ "Name" : "sext_ln132", "interface" : "wire", "bitwidth" : 12, "direction" : "READONLY"} , 
 	{ "Name" : "fc1_out", "interface" : "memory", "bitwidth" : 7, "direction" : "READONLY"} , 
 	{ "Name" : "shl_ln5", "interface" : "wire", "bitwidth" : 13, "direction" : "READONLY"} , 
 	{ "Name" : "acc_4_out", "interface" : "wire", "bitwidth" : 22, "direction" : "WRITEONLY"} ]}
# RTL Port declarations: 
set portNum 13
set portList { 
	{ ap_clk sc_in sc_logic 1 clock -1 } 
	{ ap_rst sc_in sc_logic 1 reset -1 active_high_sync } 
	{ ap_start sc_in sc_logic 1 start -1 } 
	{ ap_done sc_out sc_logic 1 predone -1 } 
	{ ap_idle sc_out sc_logic 1 done -1 } 
	{ ap_ready sc_out sc_logic 1 ready -1 } 
	{ sext_ln132 sc_in sc_lv 12 signal 0 } 
	{ fc1_out_address0 sc_out sc_lv 7 signal 1 } 
	{ fc1_out_ce0 sc_out sc_logic 1 signal 1 } 
	{ fc1_out_q0 sc_in sc_lv 7 signal 1 } 
	{ shl_ln5 sc_in sc_lv 13 signal 2 } 
	{ acc_4_out sc_out sc_lv 22 signal 3 } 
	{ acc_4_out_ap_vld sc_out sc_logic 1 outvld 3 } 
}
set NewPortList {[ 
	{ "name": "ap_clk", "direction": "in", "datatype": "sc_logic", "bitwidth":1, "type": "clock", "bundle":{"name": "ap_clk", "role": "default" }} , 
 	{ "name": "ap_rst", "direction": "in", "datatype": "sc_logic", "bitwidth":1, "type": "reset", "bundle":{"name": "ap_rst", "role": "default" }} , 
 	{ "name": "ap_start", "direction": "in", "datatype": "sc_logic", "bitwidth":1, "type": "start", "bundle":{"name": "ap_start", "role": "default" }} , 
 	{ "name": "ap_done", "direction": "out", "datatype": "sc_logic", "bitwidth":1, "type": "predone", "bundle":{"name": "ap_done", "role": "default" }} , 
 	{ "name": "ap_idle", "direction": "out", "datatype": "sc_logic", "bitwidth":1, "type": "done", "bundle":{"name": "ap_idle", "role": "default" }} , 
 	{ "name": "ap_ready", "direction": "out", "datatype": "sc_logic", "bitwidth":1, "type": "ready", "bundle":{"name": "ap_ready", "role": "default" }} , 
 	{ "name": "sext_ln132", "direction": "in", "datatype": "sc_lv", "bitwidth":12, "type": "signal", "bundle":{"name": "sext_ln132", "role": "default" }} , 
 	{ "name": "fc1_out_address0", "direction": "out", "datatype": "sc_lv", "bitwidth":7, "type": "signal", "bundle":{"name": "fc1_out", "role": "address0" }} , 
 	{ "name": "fc1_out_ce0", "direction": "out", "datatype": "sc_logic", "bitwidth":1, "type": "signal", "bundle":{"name": "fc1_out", "role": "ce0" }} , 
 	{ "name": "fc1_out_q0", "direction": "in", "datatype": "sc_lv", "bitwidth":7, "type": "signal", "bundle":{"name": "fc1_out", "role": "q0" }} , 
 	{ "name": "shl_ln5", "direction": "in", "datatype": "sc_lv", "bitwidth":13, "type": "signal", "bundle":{"name": "shl_ln5", "role": "default" }} , 
 	{ "name": "acc_4_out", "direction": "out", "datatype": "sc_lv", "bitwidth":22, "type": "signal", "bundle":{"name": "acc_4_out", "role": "default" }} , 
 	{ "name": "acc_4_out_ap_vld", "direction": "out", "datatype": "sc_logic", "bitwidth":1, "type": "outvld", "bundle":{"name": "acc_4_out", "role": "ap_vld" }}  ]}

set ArgLastReadFirstWriteLatency {
	ocr_accel_Pipeline_VITIS_LOOP_133_18 {
		sext_ln132 {Type I LastRead 0 FirstWrite -1}
		fc1_out {Type I LastRead 0 FirstWrite -1}
		shl_ln5 {Type I LastRead 0 FirstWrite -1}
		acc_4_out {Type O LastRead -1 FirstWrite 3}
		fc2_w {Type I LastRead -1 FirstWrite -1}}}

set hasDtUnsupportedChannel 0

set PerformanceInfo {[
	{"Name" : "Latency", "Min" : "133", "Max" : "133"}
	, {"Name" : "Interval", "Min" : "129", "Max" : "129"}
]}

set PipelineEnableSignalInfo {[
	{"Pipeline" : "0", "EnableSignal" : "ap_enable_pp0"}
]}

set Spec2ImplPortList { 
	sext_ln132 { ap_none {  { sext_ln132 in_data 0 12 } } }
	fc1_out { ap_memory {  { fc1_out_address0 mem_address 1 7 }  { fc1_out_ce0 mem_ce 1 1 }  { fc1_out_q0 mem_dout 0 7 } } }
	shl_ln5 { ap_none {  { shl_ln5 in_data 0 13 } } }
	acc_4_out { ap_vld {  { acc_4_out out_data 1 22 }  { acc_4_out_ap_vld out_vld 1 1 } } }
}
