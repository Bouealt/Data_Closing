from data_closing.loader.decoder.h264_decoder import H264Decoder


def test_basic_h264_decoder():
    file = "/workspaces/data_closing/data/demo/yueBCC2570_101000560942_30165_20250224180326_4_c84a9129e816823abfa0aad397cbce4b.264"
    h = H264Decoder(file)


test_basic_h264_decoder()
