"""Build a deterministic magnetic UART fixture and render both application modes."""
import json,math,os,struct,sys
from pathlib import Path
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sensor_waveform_viewer import multi_encode,QtWidgets,QtGui
from utc_delivery import DeliveryWindow,read_log
fixture=ROOT/"tests/fixtures/magnetic_uart.jsonl"
entries=[]
def record(raw,mono):entries.append(json.dumps({"raw_hex":raw.hex(),"received_mono_ms":mono}))
node=0x2345;utc=1794268800000
record(multi_encode(0x96,node,payload=bytes([1,2,2,1])+struct.pack("<I",8000)),0)
for i in range(100):
    first=i*96
    samples=[round(32768+8000*math.sin(2*math.pi*50*(first+j)/8000)) for j in range(96)]
    payload=struct.pack("<QIIIIBIIBB",utc+i*12,1000+i*12,i+1,7,110,1,8000,first,1,96)+struct.pack("<96H",*samples)
    record(multi_encode(0x97,node,flags=0x10,seq=i,payload=payload),i*12)
fixture.write_text("\n".join(entries)+"\n",encoding="utf-8")
app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
for font in ["C:/Windows/Fonts/msyh.ttc","C:/Windows/Fonts/arial.ttf"]:
    QtGui.QFontDatabase.addApplicationFont(font)
app.setFont(QtGui.QFont("Microsoft YaHei UI",9))
w=DeliveryWindow();w.show();app.processEvents()
w.import_log_text(read_log(fixture),fixture.name)
w.magnetic_panel.duration.setValue(.1);w.magnetic_panel.refresh();app.processEvents()
(ROOT/"验证").mkdir(exist_ok=True)
w.grab().save(str(ROOT/"验证/磁场模式界面.png"));w.close();app.processEvents()
w=DeliveryWindow();w.show();w.import_log_text(read_log(ROOT/"tests/fixtures/indoor_uart.jsonl"),"indoor_uart.jsonl");app.processEvents()
w.grab().save(str(ROOT/"验证/电场模式界面.png"));w.close();app.processEvents()
print("Rendered electric and magnetic modes; generated 9600-sample magnetic fixture")
