"""
Kalibrasyon aracı: bir ekran görüntüsü üzerinde tıklayarak koordinat/kutu okur.
  python tools/calibrate.py data/screens/current.png
Sol tık: noktayı yazdırır. İki tık: kutu (x,y,w,h) yazdırır -> data/episodes/epN.json'a kopyalayın.
's' tuşu: seçili kutuyu şablon olarak data/templates/minigames/<isim>.png kaydeder.
"""
import sys, cv2
img = cv2.imread(sys.argv[1]); pts = []
def cb(ev, x, y, flags, _):
    if ev == cv2.EVENT_LBUTTONDOWN:
        pts.append((x, y)); print('nokta', (x, y))
        if len(pts) == 2:
            (x1, y1), (x2, y2) = pts; print('kutu [x,y,w,h] =', [min(x1,x2), min(y1,y2), abs(x2-x1), abs(y2-y1)])
cv2.namedWindow('cal'); cv2.setMouseCallback('cal', cb)
while True:
    vis = img.copy()
    for p in pts: cv2.circle(vis, p, 5, (0,0,255), -1)
    if len(pts) == 2: cv2.rectangle(vis, pts[0], pts[1], (0,255,0), 2)
    cv2.imshow('cal', vis); k = cv2.waitKey(30) & 0xFF
    if k == ord('q'): break
    if k == ord('c'): pts.clear()
    if k == ord('s') and len(pts) == 2:
        (x1, y1), (x2, y2) = pts; name = input('şablon adı: ')
        cv2.imwrite(f'data/templates/minigames/{name}.png', img[min(y1,y2):max(y1,y2), min(x1,x2):max(x1,x2)]); print('kaydedildi')
