Option Explicit
Dim shell, files, folder, python, command, url, code, detail
Set files = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
folder = files.GetParentFolderName(WScript.ScriptFullName)
shell.CurrentDirectory = folder
python = "data\local\python\python.exe"
If Not files.FileExists(files.BuildPath(folder, python)) Then python = ".venv\Scripts\python.exe"
If Not files.FileExists(files.BuildPath(folder, python)) Then
    MsgBox "Python environment not found. In the project folder run:" & vbCrLf & _
           "py -3.12 -m venv .venv" & vbCrLf & _
           "See README.md for setup instructions.", vbExclamation, "EchoStrike"
    WScript.Quit 1
End If

command = ".\" & python & " -B -X utf8 -m studio"
url = "http://127.0.0.1:8866/"
If WScript.Arguments.Named.Exists("check") Then
    WScript.Quit shell.Run(command & " --help", 0, True)
End If

' Keep the desktop browser independent of the bundled Python process.
On Error Resume Next
code = shell.Run(command & " --ensure", 0, True)
If Err.Number <> 0 Then
    detail = Err.Description
    MsgBox "Could not start Python." & vbCrLf & detail & vbCrLf & _
           "See README.md for the PowerShell command.", vbCritical, "EchoStrike"
    WScript.Quit 1
End If
If code <> 0 Then WScript.Quit code

shell.Run url, 1, False
If Err.Number <> 0 Then
    MsgBox "EchoStrike is ready. Open this address in your browser:" & vbCrLf & _
           url & vbCrLf & Err.Description, vbExclamation, "EchoStrike"
    WScript.Quit 1
End If
On Error GoTo 0
