Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
baseDir = fso.GetParentFolderName(WScript.ScriptFullName)
pythonw = baseDir & "\facefusion\runtime\pythonw.exe"
appScript = baseDir & "\facefusion\desktop_app.py"

If Not fso.FileExists(pythonw) Then
    MsgBox "Khong tim thay " & pythonw, 16, "Loi khoi dong"
    WScript.Quit 1
End If

shell.CurrentDirectory = baseDir & "\facefusion"
shell.Run """" & pythonw & """ """ & appScript & """", 1, False
