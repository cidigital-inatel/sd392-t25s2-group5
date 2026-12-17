set ModuleHierarchy {[{
"Name" : "ocr_accel", "RefName" : "ocr_accel","ID" : "0","Type" : "sequential",
"SubInsts" : [
	{"Name" : "grp_ocr_accel_Pipeline_READ_INPUT_VITIS_LOOP_24_1_fu_171", "RefName" : "ocr_accel_Pipeline_READ_INPUT_VITIS_LOOP_24_1","ID" : "1","Type" : "sequential",
		"SubLoops" : [
		{"Name" : "READ_INPUT_VITIS_LOOP_24_1","RefName" : "READ_INPUT_VITIS_LOOP_24_1","ID" : "2","Type" : "pipeline"},]},
	{"Name" : "grp_ocr_accel_Pipeline_CONV1_POOL1_VITIS_LOOP_33_2_VITIS_LOOP_34_3_VITIS_LOOP_38_4_V_fu_184", "RefName" : "ocr_accel_Pipeline_CONV1_POOL1_VITIS_LOOP_33_2_VITIS_LOOP_34_3_VITIS_LOOP_38_4_V","ID" : "3","Type" : "sequential",
		"SubLoops" : [
		{"Name" : "CONV1_POOL1_VITIS_LOOP_33_2_VITIS_LOOP_34_3_VITIS_LOOP_38_4_VITIS_LOOP_39_5_VITIS_LOOP_45_6_VITIS_LOOP_46_7","RefName" : "CONV1_POOL1_VITIS_LOOP_33_2_VITIS_LOOP_34_3_VITIS_LOOP_38_4_VITIS_LOOP_39_5_VITIS_LOOP_45_6_VITIS_LOOP_46_7","ID" : "4","Type" : "pipeline"},]},
	{"Name" : "grp_ocr_accel_Pipeline_CONV2_POOL2_VITIS_LOOP_74_8_VITIS_LOOP_75_9_VITIS_LOOP_78_10_s_fu_194", "RefName" : "ocr_accel_Pipeline_CONV2_POOL2_VITIS_LOOP_74_8_VITIS_LOOP_75_9_VITIS_LOOP_78_10_s","ID" : "5","Type" : "sequential",
		"SubLoops" : [
		{"Name" : "CONV2_POOL2_VITIS_LOOP_74_8_VITIS_LOOP_75_9_VITIS_LOOP_78_10_VITIS_LOOP_79_11_VITIS_LOOP_84_12_VITIS_LOOP_85_13_VITIS_LOOP_86_14","RefName" : "CONV2_POOL2_VITIS_LOOP_74_8_VITIS_LOOP_75_9_VITIS_LOOP_78_10_VITIS_LOOP_79_11_VITIS_LOOP_84_12_VITIS_LOOP_85_13_VITIS_LOOP_86_14","ID" : "6","Type" : "pipeline"},]},
	{"Name" : "grp_ocr_accel_Pipeline_FC1_LAYER_VITIS_LOOP_115_15_VITIS_LOOP_116_16_VITIS_LOOP_117_s_fu_204", "RefName" : "ocr_accel_Pipeline_FC1_LAYER_VITIS_LOOP_115_15_VITIS_LOOP_116_16_VITIS_LOOP_117_s","ID" : "7","Type" : "sequential",
		"SubLoops" : [
		{"Name" : "FC1_LAYER_VITIS_LOOP_115_15_VITIS_LOOP_116_16_VITIS_LOOP_117_17","RefName" : "FC1_LAYER_VITIS_LOOP_115_15_VITIS_LOOP_116_16_VITIS_LOOP_117_17","ID" : "8","Type" : "pipeline"},]},],
"SubLoops" : [
	{"Name" : "FC2_OUTPUT","RefName" : "FC2_OUTPUT","ID" : "9","Type" : "no",
	"SubInsts" : [
	{"Name" : "grp_ocr_accel_Pipeline_VITIS_LOOP_133_18_fu_214", "RefName" : "ocr_accel_Pipeline_VITIS_LOOP_133_18","ID" : "10","Type" : "sequential",
			"SubLoops" : [
			{"Name" : "VITIS_LOOP_133_18","RefName" : "VITIS_LOOP_133_18","ID" : "11","Type" : "pipeline"},]},]},]
}]}